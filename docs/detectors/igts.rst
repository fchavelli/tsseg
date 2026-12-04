InformationGain (IGTS)
======================

IGTS – Information Gain based Temporal Segmentation.

Description
-----------

IGTS is a top-down greedy algorithm that locates the change point maximising the
information gain at each step, then repeats on the resulting sub-signals.  It
works best on multivariate series where distribution shifts across channels
provide discriminative evidence.

The wrapper automatically normalises and appends a complement to every input
channel, for both univariate and multivariate input. This lets the entropy vary
on a univariate series; callers do not need to augment the input themselves.

The change-point count is a fixed budget: the search makes ``k_max`` splits
unless every candidate location has already been selected. With the default
``k_max=10``, even a constant series receives 10 change points if enough
candidates exist. ``step`` controls the candidate grid, not an automatic
estimate of the number of changes. There is no stopping test for a small or
zero information gain.

| **Type:** change point detection
| **Supervision:** unsupervised or semi-supervised
| **Scope:** univariate and multivariate
| **Complexity:** :math:`O(d\,n + K^{2}\,d\,n/s)`, where *K* is ``k_max`` and *s*
  is ``step``: each of the *K* greedy steps scores the :math:`n/s` candidate
  locations from cumulative sums, over at most :math:`K + 1` segments

Parameters
----------

.. list-table::
   :header-rows: 1
   :widths: 20 10 10 60

   * - Name
     - Type
     - Default
     - Description
   * - ``k_max``
     - int
     - ``10``
     - Maximum number of change points. Fewer are returned when every
       candidate location (the multiples of ``step``) is already a change
       point.
   * - ``step``
     - int
     - ``5``
     - Stride for candidate locations: positive multiples of ``step`` below
       the series length. A coarser grid can limit the number of available
       splits; otherwise the count remains ``k_max``.

   * - ``axis``
     - int
     - ``0``
     - Time axis (rows with ``0``, columns with ``1``).

Usage
-----

.. code-block:: python

   from tsseg.algorithms import InformationGainDetector

   detector = InformationGainDetector(k_max=8, step=5)
   change_points = detector.fit_predict(X)

   # Univariate input is augmented automatically: one change at index 50.
   import numpy as np

   univariate_X = np.r_[np.zeros(50), np.ones(50)]
   univariate_cps = InformationGainDetector(k_max=1, step=5).fit_predict(univariate_X)
   # univariate_cps: array([50])

**Implementation:** Adapted from aeon.  BSD 3-Clause.

**Reference:** Sadri, Ren & Salim (2017), *Information Gain-based Metric for
Recognizing Transitions in Human Activities*, Pervasive and Mobile Computing.

API reference
-------------

.. automodule:: tsseg.algorithms.igts.detector
   :members:
   :show-inheritance:
   :undoc-members:
