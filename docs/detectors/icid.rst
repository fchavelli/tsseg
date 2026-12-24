iCID
====

iCID – Isolation Distributional Kernel Change Interval Detection.

Description
-----------

iCID detects *change intervals* by projecting the time series into a
high-dimensional distributional feature space (aNNEspace) and measuring
cosine-distance dissimilarity between consecutive windows. In tsseg, these
are non-overlapping blocks of ``window_size`` samples, starting at 0; the
last block may be shorter. Each block's mean embedding is compared with the
previous block's mean, and that score is assigned to every sample in the
block. The first block's raw score is zero. The scores are min-max scaled
before thresholding at their mean plus ``alpha`` times their standard
deviation. Change points mark the starts of above-threshold runs, so their
resolution follows the block boundaries.

The method is non-parametric, does not assume Gaussianity, and automatically
selects the granularity through a list of ``psi`` (sub-sample) values.

| **Type:** change point detection
| **Supervision:** fully unsupervised
| **Scope:** univariate and multivariate
| **Complexity:** :math:`O(d\,n + n^{2})` for each value of ``psi_list``: the
  approximate entropy that selects ``psi`` compares all pairs of points of the
  score

Parameters
----------

.. list-table::
   :header-rows: 1
   :widths: 20 10 10 60

   * - Name
     - Type
     - Default
     - Description
   * - ``window_size``
     - int
     - ``50``
     - Length and stride of the non-overlapping score blocks. The last
       block may be shorter.
   * - ``alpha``
     - float
     - ``0.5``
     - Sensitivity factor (higher = less sensitive).
   * - ``t``
     - int
     - ``200``
     - Iterations for aNNEspace transformation.
   * - ``psi_list``
     - list[int] / None
     - ``[2,4,8,16,32,64]``
     - Sub-sample sizes controlling granularity.
   * - ``random_state``
     - int / None
     - ``None``
     - Seed of the subsamples. ``None`` draws from NumPy's global generator
       (``numpy.random.seed``).
   * - ``axis``
     - int
     - ``0``
     - Time axis.

Usage
-----

.. code-block:: python

   from tsseg.algorithms import ICIDDetector

   detector = ICIDDetector(window_size=100, alpha=0.3)
   change_points = detector.fit_predict(X)

**Implementation:** Python translation of the authors' MATLAB code
(`IsolationKernel/iCID <https://github.com/IsolationKernel/iCID>`_:
``aNNEspace``, ``point_score``, ``best_psi``, ``best_threshold``), which is not
shipped with tsseg.  GPLv3; a copy of the licence is in
``tsseg/algorithms/icid/LICENSE``.  The MATLAB code labels each point 0 or 1
against the threshold; returning the first point of each run of 1 as a change
point is specific to tsseg.  *Origin: adapted from the original MATLAB code.*

**Reference:** Cao, Zhu, Ting, Salim, Li, Yang & Li (2024), *Detecting Change
Intervals with Isolation Distributional Kernel*, JAIR 79, 273–306.

API reference
-------------

.. autoclass:: tsseg.algorithms.ICIDDetector
   :members:
   :show-inheritance:
