HDP-HSMM
========

HDP-HSMM – Bayesian non-parametric state detection with Gibbs sampling.

Description
-----------

HDP-HSMM (Hierarchical Dirichlet Process Hidden Semi-Markov Model) is a
non-parametric Bayesian model for time series segmentation that *does not
require the number of states to be specified in advance*.  It extends the HMM
by modelling arbitrary (non-geometric) state durations through explicit duration
distributions.

The generative model (Johnson & Willsky, 2013):

- A **Hierarchical Dirichlet Process** (weak limit, ``n_max_states`` states) draws the
  global state weights and the transition distributions; self-transitions are removed,
  durations being explicit.  ``alpha`` and ``gamma`` control state reuse.
- Each state has **Normal-Inverse-Wishart** emission parameters, allowing
  multivariate Gaussian observations with learned mean and covariance.
- Each state has a shifted **Poisson** duration distribution with a Gamma prior on its
  rate (negative binomial optional).
- Inference is blocked Gibbs sampling over ``n_iter`` sweeps, as in the authors'
  ``pyhsmm``; the segmentation returned is the last sample.

| **Type:** state detection
| **Supervision:** unsupervised or semi-supervised (``n_change_points`` sets the
  prior mean duration; ``n_max_states`` caps the number of states)
| **Scope:** univariate and multivariate
| **Complexity:** :math:`O(TK(D+K))` for the duration and transition messages
  per Gibbs sweep, plus full-covariance emission work. Here *T* is the number
  of points after any block aggregation, *K* is ``n_max_states``, and *D*
  is the largest duration considered in modelled points (*T* when
  ``trunc=None``). With the default ``max_len=2000``, a longer series is
  averaged in blocks of :math:`\lceil n/2000 \rceil` points, so that
  :math:`T \leq 2000`, and the labels are expanded back to length *n*;
  ``trunc`` caps *D* in original samples. Fitted state includes a copy of
  all original observations and the expanded label sequence.

Parameters
----------

.. list-table::
   :header-rows: 1
   :widths: 22 10 10 58

   * - Name
     - Type
     - Default
     - Description
   * - ``alpha``
     - float
     - ``6.0``
     - Concentration of the transition distributions around the global weights.
   * - ``gamma``
     - float
     - ``6.0``
     - Concentration of the global state weights.
   * - ``init_state_concentration``
     - float
     - ``6.0``
     - Concentration of the initial state distribution.
   * - ``n_iter``
     - int
     - ``20``
     - Number of Gibbs sweeps (quality is flat from the second sweep).
   * - ``n_max_states``
     - int
     - ``20``
     - Weak-limit truncation of the number of states.
   * - ``n_change_points``
     - int / None
     - ``None``
     - Expected number of change points: prior mean duration of T/(n + 1) instead
       of T/3. A prior, not a constraint; overrides ``dur_beta`` and ``dur_mean``.
   * - ``trunc``
     - int / None
     - ``None``
     - Maximum segment duration in samples; ``None``: no truncation.
   * - ``kappa0``
     - float
     - ``0.25``
     - NIW pseudo-count on the mean.
   * - ``nu0``
     - float / None
     - ``None``
     - NIW degrees of freedom (default: ``d + 1 + emission_strength``).
   * - ``prior_mean``
     - float / array
     - ``0.0``
     - NIW prior mean.
   * - ``prior_scale``
     - float / array
     - ``1.0``
     - Prior expected covariance when ``nu0`` is None, else the inverse-Wishart scale.
   * - ``emission_strength``
     - float
     - ``100.0``
     - Pseudo-observations behind the prior covariance.
   * - ``dur_family``
     - str
     - ``"poisson"``
     - Duration distribution, ``"poisson"`` or ``"negbin"``.
   * - ``dur_alpha``
     - float
     - ``5.0``
     - Strength of the duration prior (Gamma shape for the Poisson rate).
   * - ``dur_beta``
     - float / None
     - ``None``
     - Gamma rate of the Poisson prior, in samples; ``None``: prior mean duration set
       by ``n_change_points``, ``dur_mean`` or T/3 (see below).
   * - ``dur_mean``
     - float / None
     - ``None``
     - Prior mean duration as a fraction of the series length, in (0, 1]; ``None``:
       1/3. Scales with the series, for both duration families.
   * - ``dur_r``
     - float
     - ``1.0``
     - Negative binomial: fixed number of failures.
   * - ``max_len``
     - int / None
     - ``2000``
     - Longer series are aggregated into blocks of
       :math:`\lceil n / \mathtt{max\_len} \rceil` points before inference.
       Labels are expanded back to the input length. Set ``None`` for
       original-resolution inference.
   * - ``block_features``
     - str
     - ``"mean"``
     - Block features when reducing: ``"mean"`` or ``"meanstd"``.
   * - ``normalize``
     - bool
     - ``True``
     - z-normalise each channel before the fit.
   * - ``init``
     - str
     - ``"states"``
     - Chain start: ``"states"`` (drawn from the prior HSMM, as pyhsmm) or ``"params"``.
   * - ``random_state``
     - int / None
     - ``None``
     - Seed of the sampler. ``None`` draws from NumPy's global generator
       (``numpy.random.seed``).
   * - ``axis``
     - int
     - ``0``
     - Time axis.

Prior mean duration
-------------------

The prior mean segment duration sets the scale of the segmentation: a Poisson
duration has a standard deviation of only :math:`\sqrt{m}` around a mean
:math:`m`. Without other information, :math:`m` is a third of the (reduced) series
length, which suits series with a few long segments and merges many short ones.
``n_change_points`` (guided mode) sets :math:`m = T / (n + 1)`; ``dur_mean`` sets it
as a fraction of the length, for an unsupervised search over the segment scale;
``dur_beta`` keeps an absolute Gamma rate, in samples. The sample may still have
more or fewer change points than ``n_change_points``.

Usage
-----

.. code-block:: python

   from tsseg.algorithms import HdpHsmmDetector

   detector = HdpHsmmDetector()
   states = detector.fit_predict(X)

   # guided: about 10 change points expected
   states = HdpHsmmDetector(n_change_points=10).fit_predict(X)

**Implementation:** NumPy/SciPy Gibbs sampler, forward messages compiled with numba
when it is installed (``tsseg[accelerators]``; otherwise interpreted, about 100 times
slower), checked against ``pyhsmm`` and against exact enumeration.  *Origin: new code.*
Replaces an earlier ``pyhsmm``-backed implementation and a
first NumPy implementation (``HdpHsmmDetectorV1``), both removed.

**References:** Johnson & Willsky (2013), *Bayesian Nonparametric Hidden Semi-Markov
Models*, JMLR 14, for the model and the sampler implemented here; Johnson & Willsky
(2010), *The Hierarchical Dirichlet Process Hidden Semi-Markov Model*, UAI, the
conference paper that introduced the model.

API reference
-------------

.. autoclass:: tsseg.algorithms.HdpHsmmDetector
   :members:
   :show-inheritance:
