Seeded Binary Segmentation
==========================

Seeded binary segmentation (SeedBS) and wild binary segmentation (WBS).

Description
-----------

Binary segmentation searches its best split on the whole series, then on each
half: a change point lying between two others of opposite sign can stay
hidden. SeedBS computes the best split of every interval of a fixed,
deterministic collection, the *seeded intervals*: layers of evenly spread,
overlapping intervals whose length decays by a factor ``decay`` from one layer
to the next, :math:`O(n \log n)` points in all. A selection rule then keeps
some of these candidates:

* ``"greedy"``: the largest gain first; every interval containing it is
  dropped, and so on (as in WBS);
* ``"narrowest"``: among the intervals whose gain exceeds the threshold, the
  narrowest first (narrowest over threshold), which the consistency theory of
  the paper covers.

The number of change points comes from ``n_cps``, from a threshold
``penalty`` on the gain, or, by default, from the strengthened Schwarz
information criterion (sSIC) along the solution path, as in the experiments
of the paper. ``intervals="wild"`` draws ``n_intervals`` random intervals
instead (WBS; the whole series is always a candidate). With the greedy
selection, ``augment=True`` also examines in its entirety each segment
between two selected change points, the optional augmentation of WBS.

The gain of a split is the decrease of a ruptures cost: for ``"l2"``, the
squared CUSUM statistic of the papers, summed over channels.

| **Type:** change point detection
| **Supervision:** unsupervised or semi-supervised
| **Scope:** univariate and multivariate
| **Complexity:** :math:`O(n \log n)` cost evaluations (seeded intervals)

Parameters
----------

.. list-table::
   :header-rows: 1
   :widths: 20 10 10 60

   * - Name
     - Type
     - Default
     - Description
   * - ``n_cps``
     - int / None
     - ``None``
     - Number of change points (guided mode). Takes precedence over
       ``penalty``.
   * - ``penalty``
     - float / None
     - ``None``
     - Threshold on the gain. ``None``: the sSIC picks the model
       (``model="l2"`` only).
   * - ``intervals``
     - str
     - ``"seeded"``
     - ``"seeded"`` (SeedBS) or ``"wild"`` (WBS, random intervals).
   * - ``decay``
     - float
     - :math:`2^{-1/2}`
     - Decay of the seeded interval lengths, in :math:`[1/2, 1)`; closer to
       1: more intervals, slower and more accurate.
   * - ``n_intervals``
     - int
     - ``5000``
     - Number of random intervals (``intervals="wild"``).
   * - ``selection``
     - str
     - ``"greedy"``
     - ``"greedy"`` or ``"narrowest"``.
   * - ``augment``
     - bool
     - ``False``
     - With ``selection="greedy"``: also examine each segment between two
       selected change points in its entirety (optional augmentation of
       WBS, Fryzlewicz, 2014, Sec. 3.3); off in the greedy selection of the
       paper.
   * - ``alpha``
     - float
     - ``1.01``
     - Exponent of the sSIC penalty :math:`k\,(d+1)/2\,\log(n)^\alpha`.
   * - ``max_cps``
     - int
     - ``50``
     - Largest number of change points the sSIC considers (the criterion
       needs a bound); a series with more gets ``max_cps`` at most,
       and one with fewer than 200 points, ``n // 4`` at most. With
       ``selection="narrowest"``, the solution path stops at its first
       solution with more change points (NOT evaluates all those with at
       most 25).
   * - ``model``
     - str
     - ``"l2"``
     - Ruptures cost (``"l2"``, ``"l1"``, ``"rbf"``, ``"linear"``,
       ``"normal"``, ``"cosine"``).
   * - ``min_size``
     - int
     - ``1``
     - Minimum number of points on each side of a split; shorter intervals
       are dropped (``1``: the ``m = 2`` of the paper).
   * - ``cost_params``
     - dict / None
     - ``None``
     - Keyword arguments of the ruptures cost.
   * - ``backend``
     - str
     - ``"auto"``
     - Backend of the best split, as for :doc:`binseg`.
   * - ``random_state``
     - int / None
     - ``None``
     - Seed of the random intervals. With ``intervals="wild"`` and no seed,
       the estimator carries the ``non_deterministic`` tag.
   * - ``axis``
     - int
     - ``0``
     - Axis representing time.

Usage
-----

.. code-block:: python

   from tsseg.algorithms import SeededBinSegDetector

   # Unknown number of change points: sSIC
   change_points = SeededBinSegDetector().fit_predict(X)

   # Narrowest-over-threshold selection, known number of change points
   detector = SeededBinSegDetector(selection="narrowest", n_cps=3)
   change_points = detector.fit_predict(X)

   # Wild binary segmentation
   detector = SeededBinSegDetector(intervals="wild", random_state=0)
   change_points = detector.fit_predict(X)

**Implementation:** written from the papers (the authors' code has no license;
the R packages ``wbs`` and ``not`` are GPL-2.0-only). The sSIC assumes
Gaussian noise; for a multivariate series each channel has its own variance
and each change point counts :math:`d + 1` parameters, an extension that is
not in the papers. So that the gain weighs the channels as the criterion
does, with ``model="l2"`` and the sSIC or ``n_cps`` each channel of a
multivariate series is first divided by its noise level, the median absolute
deviation estimate :math:`\operatorname{median}|\Delta x| /
(\sqrt{2}\,\Phi^{-1}(3/4))` of the papers (the standard deviation of
:math:`\Delta x` over :math:`\sqrt{2}` when more than half the differences
are 0; a constant channel is left as it is): the result does not depend on
the scale of each channel. A univariate series, or a threshold ``penalty``
(in the units of the series), uses the series as given. In guided mode with
``selection="narrowest"``, the first solution with at least ``n_cps`` change
points is cut to the ``n_cps`` largest gains, a choice of this
implementation (the papers have no guided mode).

**References:** Kovács, Bühlmann, Li and Munk (2023), Biometrika; Fryzlewicz
(2014), The Annals of Statistics; Baranowski, Chen and Fryzlewicz (2019),
Journal of the Royal Statistical Society B.

API reference
-------------

.. autoclass:: tsseg.algorithms.SeededBinSegDetector
   :members:
   :show-inheritance:
