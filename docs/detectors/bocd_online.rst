BOCD online
===========

Bayesian online change point detection (Adams & MacKay, 2007) – the run
length posterior updated point by point, with an event each time the most
probable run starts after the previous change point.

Description
-----------

The *run length* is the number of points since the last change point. After
each point, the detector updates its posterior distribution by the recursion
of Algorithm 1 of the paper: each run either grows by one point, with
probability ``1 - 1/hazard_lambda``, or ends, and each point is weighed by
its predictive density under the statistics of its run. Segments are
Gaussian with unknown mean and variance under a conjugate Normal-Gamma
prior, so the predictive is a Student-t density and the posterior is exact
(up to the optional pruning of the longest run lengths).
Unlike :doc:`BOCD <bocd>`, which decodes a partition from the whole series
(Fearnhead, 2006), every quantity depends on past points only.

The paper derives the posterior and states no rule to declare a change point;
its figures show that the most probable run length drops to a few points at
the abrupt changes (the "drops to zero run-length" of Section 3.1). The detector emits an event when the most probable run
length :math:`\hat r_t \geq 1` starts at least ``min_distance`` points after
the previous change point and the posterior probability of the runs that the
rule accepts (at least one point, starting at least ``min_distance`` points
after the previous change point) reaches ``min_probability``: the position is
the first point of that run,
:math:`t - \hat r_t + 1`, the detection time is :math:`t`, and the score is
that probability. The run of length 0, which holds no point yet, is left out
of the comparison and of the probabilities: its posterior is always
:math:`1 / \lambda`, whatever the data.

See :ref:`online-detectors` for the ``update`` API and the events it returns.

| **Type:** change point detection, online
| **Mode:** non-guided
| **Scope:** univariate and multivariate (independent channels)
| **Complexity:** :math:`O(R\,d)` time and memory per point, where *R* is the
  number of run lengths kept (:math:`t + 2` without pruning; of the order of
  the expected run length with pruning)

Parameters
----------

.. list-table::
   :header-rows: 1
   :widths: 20 12 12 56

   * - Name
     - Type
     - Default
     - Description
   * - ``hazard_lambda``
     - float
     - ``250``
     - Expected segment length :math:`\lambda` of the geometric prior on the
       intervals between change points; hazard :math:`1/\lambda`.
   * - ``mu``
     - float
     - ``0.0``
     - Prior mean of the observations of a segment, in data units.
   * - ``kappa``
     - float
     - ``1.0``
     - Strength of the prior mean (pseudo-observations).
   * - ``alpha``
     - float
     - ``0.1``
     - Shape of the Gamma prior on the precision of a segment.
   * - ``beta``
     - float
     - ``0.01``
     - Rate of the Gamma prior on the precision, in squared data units.
   * - ``prune_threshold``
     - float
     - ``1e-4``
     - Posterior mass of the longest run lengths discarded after each point
       (Section 2.4); ``0`` computes the exact posterior.
   * - ``min_distance``
     - int
     - ``25``
     - Minimum number of points between two change points, and before the
       first one.
   * - ``min_probability``
     - float
     - ``0.99``
     - Posterior probability that a change occurred since the previous one, from
       which it is emitted. ``0`` emits as soon as the most probable run is a new
       one, whatever its probability.
   * - ``n_scaling``
     - int
     - ``0``
     - Points at the start of the stream used to standardise each channel, so
       that the priors fit data in any unit. They are held back, then processed
       together: no change is reported before the last of them. ``0`` uses the
       data as they are.
   * - ``axis``
     - int
     - ``0``
     - Time axis of the input.

``hazard_lambda=250`` is the paper's value for its well-log and Dow Jones
examples (Sections 3.1 and 3.2; the Dow Jones model has a zero mean, which
this model only approaches as ``kappa`` grows). The paper sets the priors for
each data set, in data units, and none of the defaults comes from it: they
are those of the example of the hildensia/bayesian_changepoint_detection
library (MIT), used there with :math:`\lambda = 250`. The data are not
standardised, since an online detector cannot use the whole series: set
``mu`` and ``beta`` to the scale of the data. With the defaults, on three
segments with mean shifts of four noise standard deviations, both changes
are found on the series and on the series times 1,000, none on the series
times 0.001 or plus 100,000; ``n_scaling=100`` finds both in the four cases.
``min_distance=25`` is the minimum segment
length of :doc:`BOCD <bocd>`. On ten series of 10,000 standard normal points,
the defaults emit no false alarm, against about 4.5 per 10,000 points with
``min_probability=0``. On autocorrelated points, which the model does not
describe, they still emit many.

Usage
-----

.. code-block:: python

   import numpy as np
   from tsseg.algorithms import BOCDOnlineDetector

   rng = np.random.default_rng(0)
   X = np.concatenate([rng.normal(0, 1, 300), rng.normal(5, 1, 300)])

   det = BOCDOnlineDetector()
   for start in range(0, X.size, 100):          # a stream, 100 points at a time
       for event in det.update(X[start : start + 100]):
           print(event["position"], event["detection_time"], event["score"])
   det.run_length_posterior_                    # P(r_t = r | x_1..t), r = 0, 1, ...

   BOCDOnlineDetector().fit_predict(X)          # batch use: replay of the stream

Implementation notes
--------------------

- Run length convention of Algorithm 1: the stream starts with a change
  point (:math:`P(r_0 = 0) = 1`); after the point of index *t*, a run length
  :math:`r \geq 1` holds the points :math:`t - r + 1` to *t*, and
  :math:`r = 0` means that a segment starts at the next point. The
  probability of ending a run uses the predictive of that run, and a new run
  restarts from the prior. With a constant hazard,
  :math:`P(r_t = 0 \mid x_{1:t}) = 1/\lambda` at every point: a change
  becomes visible on the points that follow it. Figure 1(b) of the paper
  counts run lengths one point later (:math:`r_t = 0` at the first point of
  a segment); positions here follow Algorithm 1.
- The posterior is computed in log space; tests check it against an
  independent implementation of Algorithm 1 in probability space at every
  point (differences below :math:`10^{-12}`).
- Emission rule: not in the paper (see above). Events are final: if the most
  probable run later goes back to a longer one, the event stays. As evidence
  accumulates, the most probable start of a new run often moves by a few
  points; ``min_distance`` keeps such a move from emitting a second event
  (with ``min_distance=1``, four of the seven changes of the well-log subset
  below emit a second event, one point after the first).
- Multivariate series: each channel has its own mean and variance, the
  channels are independent given the run length (a diagonal Gaussian model),
  and the prior is the same for every channel. The paper's examples are
  univariate; :doc:`BOCD <bocd>` models a full covariance matrix.
- Pruning (Section 2.4): the longest run lengths whose total mass is below
  ``prune_threshold`` are discarded and the rest is renormalised. In the
  worst case (no change), cost and memory still grow linearly with the
  number of points seen (tag ``online:memory="growing"``).
- Reproduction (``tests/reproduction/test_bocd_online_paper.py``), on the
  paper's well-log series (4,050 points), with :math:`\lambda = 250`, prior
  mean :math:`1.15 \times 10^5` and :math:`\sigma = 10^4` (read as a Gamma
  prior on the precision with shape 1 and rate :math:`\sigma^2`; the paper
  does not say how :math:`\sigma` enters): in the 1,100-point subset of
  Figure 2, seven events, detected 0 to 3 points from the drops of the most
  probable run length read off the figure, and none elsewhere. The paper
  reports no change point list or score.
- Not implemented: the predictive distribution of the next point (equation
  (1), step 9 of Algorithm 1, drawn in Figures 2 and 3), the initialisation
  by the survival function when the stream starts inside a segment (Section
  2.2) and non-constant hazards (equation (5)).

Reference
---------

Adams, R. P. and MacKay, D. J. C. (2007). Bayesian online changepoint
detection. arXiv:0710.3742. https://arxiv.org/abs/0710.3742

API reference
-------------

.. autoclass:: tsseg.algorithms.BOCDOnlineDetector
   :members:
   :show-inheritance:
