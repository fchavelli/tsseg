gridcp
======

gridcp – online change point detection that runs an offline two-sample test
on a sparse dynamic geometric grid of split points, at a cost of
:math:`O(\log n)` per point.

Description
-----------

After each new point, gridcp evaluates a two-sample test statistic, the
*score*, at a set of candidate split points, and raises an alarm when the
penalised score at one of them exceeds a threshold :math:`\lambda`:

.. math::

   \max_{b \in B(t)} \frac{S^{(t)}_b}{\mathrm{pen}(t)} > \lambda,

where :math:`t` is the number of points since the last reset and
:math:`S^{(t)}_b` the score of a change at the point :math:`b` (counted from
1), after the first :math:`n_1 = b - 1` points. A full scan over every split costs :math:`O(t)` per point. gridcp
instead uses the *dynamic geometric grid* :math:`B(t)` of Moen (2026): the
lags :math:`t + 1 - b` are spaced geometrically (dense near the present), so
there are :math:`O(\log t)` of them, any lag :math:`d \le t/2` has one
between :math:`d/2` and :math:`d`, and every split of :math:`B(t+1)` is either in
:math:`B(t)` or new. Each split keeps the running sums of the points before
it, recycled from one point to the next, so memory is also
:math:`O(\log t)`.

The scores are Gaussian likelihood ratio statistics (twice the log
likelihood ratio), computed per channel from running sums of :math:`x` and
:math:`x^2`:

- ``"gaussian_mean"`` (default): change in mean, unknown variance constant
  across the change, :math:`t (\log \hat\sigma^2 - \log
  \hat\sigma^2_{\mathrm{pooled}})`;
- ``"cusum"``: change in mean, known unit variance, the squared CUSUM
  :math:`\frac{n_1 n_2}{t} (\bar x_1 - \bar x_2)^2`;
- ``"gaussian_variance"``: change in variance, known zero mean;
- ``"gaussian_mean_or_variance"``: change in mean and/or variance,
  :math:`t \log \hat\sigma^2 - n_1 \log \hat\sigma^2_1 - n_2 \log
  \hat\sigma^2_2`.

The per-channel statistics are combined by their maximum (``"max"``,
:math:`M` = number of channels, ``df`` = 1, or 2 for
``"gaussian_mean_or_variance"``) or their sum (``"sum"``, :math:`M = 1`,
``df`` times the number of channels), centred by ``df`` and divided by the
chi-squared penalty

.. math::

   \mathrm{pen}(t) = \log(tM) + \sqrt{\mathrm{df} \, \log(tM)},

which grows with :math:`t`. Its effect on false-alarm risk depends on the
score and the noise of the stream: see :ref:`online-threshold` to measure
it on change-free data.

At an alarm, the event position is the split of maximum score, and the
detector is reset: every sum and split is discarded and monitoring restarts
at the next point, the paper's procedure for several changes.

See :ref:`online-detectors` for the ``update`` API and the events it returns.

| **Type:** change point detection, online
| **Mode:** non-guided
| **Scope:** univariate and multivariate (Gaussian scores per channel)
| **Complexity:** :math:`O(d \log n)` time per point and :math:`O(d \log
  n)` memory, where *n* is the number of points since the last reset and
  *d* the number of channels

Parameters
----------

.. list-table::
   :header-rows: 1
   :widths: 20 12 18 50

   * - Name
     - Type
     - Default
     - Description
   * - ``score``
     - str
     - ``"gaussian_mean"``
     - ``"gaussian_mean"``, ``"cusum"``, ``"gaussian_variance"`` or
       ``"gaussian_mean_or_variance"`` (see above).
   * - ``threshold``
     - float
     - ``2.8``
     - Threshold :math:`\lambda` on the penalised score. The value of the
       paper's well-log example (``"gaussian_mean"`` with the penalty),
       calibrated by the authors on that series (bootstrap) to a false
       alarm probability of 5%. A lower bound when ``n_calibration > 0``:
       the threshold in use is ``threshold_``.
   * - ``aggregation``
     - str
     - ``"max"``
     - ``"max"`` (change in few channels) or ``"sum"`` (change spread over
       many channels).
   * - ``enable_penalty``
     - bool
     - ``True``
     - Divide by :math:`\mathrm{pen}(t)`; ``False`` uses the constant
       penalty 1 (for a target average run length; the threshold scale
       then differs).
   * - ``n_calibration``
     - int
     - ``300``
     - Points at the start of the stream used as a training period: no
       change is detected on them, then the threshold is set to
       ``threshold_factor`` times the largest penalised score they reach, or
       ``threshold`` if larger. ``0`` uses ``threshold`` from the first
       point. See :ref:`online-calibration`.
   * - ``threshold_factor``
     - float
     - ``1.5``
     - Multiple of the largest penalised score of the calibration period (the
       paper's 1.5 for FOCuS).
   * - ``axis``
     - int
     - ``0``
     - Time axis of the input.

The attributes ``statistic_`` (largest penalised score at the last point,
since the last reset), ``threshold_`` (threshold in use, ``inf`` during the
calibration) and ``n_candidates_`` (split points in the grid of the current
run) are set once the stream has started.

Usage
-----

.. code-block:: python

   import numpy as np
   from tsseg.algorithms import GridCPDetector

   rng = np.random.default_rng(0)
   X = np.concatenate([rng.normal(0, 1, 500), rng.normal(2, 1, 500)])

   det = GridCPDetector()
   for start in range(0, X.size, 100):          # a stream, 100 points at a time
       for event in det.update(X[start : start + 100]):
           print(event["position"], event["detection_time"], event["score"])

   GridCPDetector().fit_predict(X)  # batch use: replay of the stream

A threshold is specific to the data, the score, the aggregation, the
penalty, the number of channels and the horizon it was calibrated for; the
paper calibrates it by Monte Carlo simulation of change-free streams, or
from change-free data (Section 5). The simulation is not implemented; the
default ``n_calibration=300`` calibrates the threshold on the start of the
stream (:ref:`online-calibration`), and leaves out of it a change that falls
there; several changes there can still raise the threshold. With the fixed
threshold (``n_calibration=0``), on white noise, the ``"gaussian_mean"``
detector raised an alarm within the first 675 points on 7.5% of 200 series,
and once in ten series of 100,000 points (the penalty grows with the run).
With ``enable_penalty=False`` the score is not divided by the penalty, and
the default threshold raises an alarm on almost every such series: set the
threshold on the scale of the centred likelihood ratio (25 gave no alarm on
200 such series).
``"cusum"`` assumes unit variance and ``"gaussian_variance"`` a zero mean:
standardise or centre the stream with statistics of a change-free stretch
(the detector has no calibration ``fit``), not of the whole series, which
would use future points.

The event position is the split of maximum score at the alarm, an estimate
restricted to the grid: when a change is detected within a few points, it is
often the last split allowed by the minimum segment size (two points before
the alarm for ``"gaussian_mean"``); when it is detected late, its lag is
within a factor 2 of the true one. The paper evaluates alarm times only and
warns that such localisation may place a change too early (Section 7).
Splits and channels with a variance estimate that is not positive score 0,
as in the package, so a segment of constant values (a noise-free step) does
not raise the variance scores.

Implementation notes
--------------------

- The grid update, the alarm rule, the penalty, the aggregations and the
  four scores follow the authors' package gridcp 0.1.0 (MIT; see the
  ``LICENSE`` file of ``tsseg/algorithms/gridcp/``), in NumPy rather than
  Numba. Tests compare the events, and the score of the first alarm, with
  those of the package on 16 settings (scores, aggregations, penalty on and off), the grid with
  Figure 1 of the paper and its three properties, and the scores with the
  formulas of Appendix A.2 at every split.
- The paper reports alarm times; the event position is the split of
  maximum score at the alarm (the package's ``max_split_point``), and the
  detection time is the alarm time.
- Unlike the package, the shift-invariant scores (all but
  ``"gaussian_variance"``) sum each run after subtracting its first point:
  same statistics, but accurate on streams far from zero.
- Not implemented: the full-covariance scores, the regression scores, the
  exponential family GLR and NPFOCuS scores, the ``"max-sum"`` and
  per-channel aggregations (one threshold per output), and the Monte Carlo
  calibration of the threshold.
- Reproduction (``tests/reproduction/test_gridcp_well_log.py``), on the
  well-log series of the TCPD benchmark used by the paper (Section 3.2,
  Figure 2): with the defaults, the 14 alarm times, positions and scores of
  the official package are reproduced exactly (scores within
  :math:`10^{-12}`).

References
----------

Moen, P. A. J., Nielsen, S. G., Urheim, E. B., Tveten, M. and Glad, I. K.
(2026). gridcp: Fast online changepoint detection in Python.
arXiv:2608.18695.

Moen, P. A. J. (2026). A grid-based methodology for fast online changepoint
detection. arXiv:2504.09573.

API reference
-------------

.. autoclass:: tsseg.algorithms.GridCPDetector
   :members:
   :show-inheritance:
