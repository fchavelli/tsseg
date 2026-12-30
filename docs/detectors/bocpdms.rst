BOCPDMS
=======

Bayesian online change point detection with model selection (Knoblauch &
Damoulas, 2018) – the joint posterior of the run length and of the model of
the current segment, over a universe of Bayesian autoregressions, with an
event each time the last segment of the MAP segmentation starts after the
previous change point.

Description
-----------

BOCPDMS extends :doc:`BOCD online <bocd_online>` to a *model universe*: each
segment is described by one of several conjugate Bayesian models, here
Bayesian autoregressions (BAR) or vector autoregressions (BVAR) of lag
lengths ``min_lag`` to ``max_lag``, with a Normal-inverse-Gamma prior
(eqs. 10a–10d of the paper). After each point, the detector updates the joint
probabilities :math:`p(y_{1:t}, r_t, m_t)` of the run length :math:`r_t` and
of the model :math:`m_t` by the recursion of eqs. (3)–(5b): a run grows with
probability :math:`1 - 1/\lambda` and keeps its model, or a new run starts
with probability :math:`1/\lambda`, with a model drawn from the uniform model
prior. The predictive of a point given a run is a multivariate Student-t
density, so the paper's recursion is computed exactly, up to the pruning of
run lengths (the
``max_run_lengths`` most probable ones of each model are kept, Section 5.1).
The maximum a posteriori (MAP) segmentation of Fearnhead & Liu (2007),
eq. (9), is extended by one point at each step.

The paper outputs the MAP segmentation at each time and states no rule to
declare a change point on a stream. The detector emits an event when the last
segment of the current MAP segmentation starts at least ``min_distance``
points after the previous change point (or the start of the stream) and is
not the first segment of its model: the position is the first point of that
segment, the detection time the current point, and the score the posterior
probability of the runs that start at least ``min_distance`` points after the
previous change point. Events are final.

See :ref:`online-detectors` for the ``update`` API and the events it returns.

| **Type:** change point detection, online
| **Mode:** non-guided
| **Scope:** univariate and multivariate (shared error variance)
| **Complexity:** For *R* run lengths under consideration per model
  (``max_run_lengths + 1`` at most), the linear solves per point take
  :math:`O(Rdk^3)` for AR with *d* channels and :math:`k = L + 1`
  regressors at lag *L*. For VAR they take :math:`O(R(k^3 + dk^2))`
  with :math:`k = Ld + 1`. Sum over all lags and model types. The MAP
  recursion stores one value per point in addition to the live statistics
  and the event log. With 16 channels and the default lags, VAR is the
  slower model: 4,096 points took about 15 s in VAR mode against 6 s in AR
  mode on one laptop core.

Parameters
----------

.. list-table::
   :header-rows: 1
   :widths: 20 12 12 56

   * - Name
     - Type
     - Default
     - Description
   * - ``min_lag``
     - int
     - ``1``
     - Smallest lag length *L* of the universe; a model of lag *L* starts at
       the point of index *L*.
   * - ``max_lag``
     - int
     - ``3``
     - Largest lag length (one model per lag from ``min_lag`` to
       ``max_lag``).
   * - ``models``
     - str
     - ``"ar"``
     - ``"ar"``: each channel regressed on its own past values; ``"var"``:
       on the past values of every channel; ``"ar+var"``: both. Identical on
       a univariate series.
   * - ``hazard_lambda``
     - float
     - ``100``
     - Expected segment length :math:`\lambda`; constant hazard
       :math:`1/\lambda`.
   * - ``prior_a``, ``prior_b``
     - float
     - ``1.0``
     - Shape and scale of the inverse-Gamma prior on the error variance.
   * - ``prior_mean_scale``
     - float
     - ``0.0``
     - Prior mean of every regression coefficient (intercepts included).
   * - ``prior_var_scale``
     - float
     - ``0.075``
     - Prior variance of the coefficients, in units of the error variance.
   * - ``max_run_lengths``
     - int
     - ``50``
     - Most probable run lengths kept per model after each point.
   * - ``min_distance``
     - int
     - ``25``
     - Minimum number of points between two change points, and before the
       first one.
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

The priors, lags, hazard and pruning are those of the official end-to-end
test on the Nile data (``test_nile_example.py``; the example script uses a
prior variance of 0.0075); the official example standardises the whole series
first, which an online detector cannot do: set ``n_scaling`` to scale the
stream on its first points. Without it, set ``prior_b`` to the variance of the
noise, and raise ``prior_var_scale`` (for example to 100) when the level is far
from 0: the default makes a new segment costly there, and the detector can stay
silent. The same holds on smooth, autocorrelated series.
``min_distance=25`` is that of :doc:`BOCD online <bocd_online>`.

Usage
-----

.. code-block:: python

   import numpy as np
   from tsseg.algorithms import BOCPDMSDetector

   rng = np.random.default_rng(0)
   X = np.concatenate([rng.normal(0, 1, 300), rng.normal(4, 1, 300)])

   det = BOCPDMSDetector()
   for start in range(0, X.size, 100):          # a stream, 100 points at a time
       for event in det.update(X[start : start + 100]):
           print(event["position"], event["detection_time"], event["score"])
   det.model_names_, det.model_posterior_       # p(m_t | y_1..t)
   det.run_length_posterior_                    # run lengths and p(r_t | y_1..t)

   BOCPDMSDetector().fit_predict(X)             # batch use: replay of the stream

Implementation notes
--------------------

- NumPy port of the recursion of the official code (bocpdms, MIT, commit
  ``f2dbdb5``), for BAR and unrestricted BVAR models without exogenous
  regressors. As in eqs. (4)–(5a) and the official code, the joint
  probability of a growing run is also multiplied by the conditional model
  posterior :math:`q(m_{t-1} \mid y_{1:t-1}, r_{t-1})` of eq. (6f) (so the
  recursion is not the exact posterior under (1a)–(1b)), and the MAP
  recursion uses the joint probabilities normalised by the evidence: with the
  unnormalised joint printed in eq. (9), the data before each segment would
  count twice (no change point at all on the Nile data). A
  model of lag *L* enters at the point of index *L* with one run weighed by
  its exact prior predictive and its model prior, renormalised over the
  models that model the current point (the paper's experiments use a uniform
  prior).
- Deviations from the official code: the posterior shape of the
  inverse-Gamma grows by :math:`d/2` per point of *d* channels (the official
  code adds 1/2 whatever *d*); the prior predictive of a new run is the exact
  Student-t density (the official code uses the first-order approximation
  :math:`I - z^\top V_c z` of its precision and bounds the log density by
  0); the stream starts with a change point (the official code also keeps a
  run started before the stream, with probability :math:`10^{-12}`).
- Tests check the run length and model posteriors at every point against an
  independent implementation that computes each predictive from batch
  Normal-inverse-Gamma evidences with the full stacked design matrix
  (relative differences below :math:`10^{-9}`), and the events against its
  MAP segmentation.
- Reproduction (Nile, Section 6.1, marked ``reproduction``): the first event
  is at 721 CE (the paper reports a single change point around 715 CE; the
  official test, with hyperparameter optimisation, one at 1-based time 101,
  722 CE). Two more events follow on isolated years (809 and 878 CE): the
  final MAP segmentation of the stream holds a single change (717 CE), as the
  paper; the extra events come from the emission rule, which makes each
  passing MAP change point final.
- Not implemented: the online optimisation of the prior hyperparameters
  (Section 4, eq. 12), the robust variant with :math:`\beta`-divergences
  (RBOCPDMS, Knoblauch, Jewson & Damoulas, 2018), spatially structured BVARs
  (Section 3.4), exogenous regressors, predictions and Bayes factors
  (Section 2.3).

Reference
---------

J. Knoblauch and T. Damoulas, "Spatio-temporal Bayesian on-line changepoint
detection with model selection," *Proceedings of the 35th International
Conference on Machine Learning (ICML)*, PMLR 80, pp. 2718–2727, 2018.
`arXiv:1805.05383 <https://arxiv.org/abs/1805.05383>`_

API reference
-------------

.. autoclass:: tsseg.algorithms.BOCPDMSDetector
   :members:
   :show-inheritance:
