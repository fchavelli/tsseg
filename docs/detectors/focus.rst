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

See :ref:`online-detectors` for the ``update`` API and the events it returns.

| **Type:** change point detection, online
| **Supervision:** unsupervised
| **Scope:** univariate (change in mean, Gaussian noise of known scale)
| **Complexity:** about :math:`O(\log n)` time per point, where *n* is the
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
     - Detection threshold on the likelihood ratio statistic, in units of
       ``sigma``. The value of the first example of the authors' package;
       the paper sets thresholds by simulation for a target average run
       length.
   * - ``sigma``
     - float
     - ``1.0``
     - Known standard deviation of the noise; the stream is divided by it.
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

The statistic assumes unit variance after division by ``sigma``: on a stream
of another scale, set ``sigma`` (for example, the standard deviation of a
change-free stretch), or the threshold loses its meaning.

Implementation notes
--------------------

- The candidate pruning and the statistic follow the univariate Gaussian
  core of the authors' package ``focus-cpt`` 0.1.11 (GPL-3.0-or-later; see
  the ``LICENSE`` file of ``tsseg/algorithms/focus/``). Tests compare the
  statistic with the maximum over every change time, at every point.
- A change is detected when the statistic is strictly greater than the
  threshold, as in the package (the paper's Algorithm 1 uses
  :math:`\ge`). The event score is the statistic at detection.
- The paper and the package stop at the first detection. To detect several
  changes, the paper's application (Section 5) restarts at the estimated
  change; it also inflates the threshold after each detection by a factor
  :math:`\log \tau_s / \log(\tau_s - \tau_{s-1})`, which this detector does
  not do.
- Not implemented: FOCuS0 (known pre-change mean), the robust biweight loss
  of R-FOCuS (used by the paper on its real data), and the package's other
  models (Poisson, Bernoulli, Gamma, non-parametric, autoregressive,
  multivariate).
- On white noise of unit variance, the default threshold raises about 1.4
  false alarms per 10,000 points (14 on 100,000).
- Reproduction (``tests/reproduction/test_focus_nab.py``), on the ten AWS
  Cloudwatch CPU series of the Numenta Anomaly Benchmark used by the paper
  (Section 5), each divided by the standard deviation of its first 15%: the
  statistic equals the brute-force likelihood ratio at every point (largest
  relative error 1.4e-11), with at most 39 candidates per point. With the
  defaults, 16 of the 17 labelled anomalies have a detection within
  :math:`0.05 n`, but only 157 of the 545 detections are within such a
  window: the Gaussian statistic reacts to the outliers and bursts of these
  series, which is why the paper uses R-FOCuS there (precision 0.58, recall
  0.82, Table 1; not reproduced).

References
----------

Romano, G., Eckley, I. A., Fearnhead, P. and Rigaill, G. (2023). Fast online
changepoint detection via functional pruning CUSUM statistics. *Journal of
Machine Learning Research*, 24(81), 1–36.
https://jmlr.org/papers/v24/21-1230.html

Romano, G., Ward, K., Fan, Y., Rigaill, G., Runge, V., Eckley, I. A. and
Fearnhead, P. (2026). focus and focus-cpt: fast online changepoint detection
in R and Python. arXiv:2607.19961.
