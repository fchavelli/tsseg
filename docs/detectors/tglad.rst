tGLAD
=====

tGLAD – temporal Graph-difference change point detection.

Description
-----------

tGLAD segments multivariate time series by tracking the evolution of
conditional independence (CI) graphs over time.  A sliding window converts the
series into overlapping intervals.  For each interval, uGLAD estimates a
precision matrix :math:`\Theta`, whose partial correlations
:math:`-\Theta_{pq} / \sqrt{\Theta_{pp} \Theta_{qq}}` are the edges of the CI
graph.  The score of a window is the absolute second difference, across
windows, of the sum of its partial correlations.  In place of the allocation
algorithm of the paper, tsseg returns the start of each window whose score
reaches ``threshold``, keeping change points at least ``min_spacing`` apart.

uGLAD unrolls the alternating minimisation of the graphical lasso into a small
network: ``glad_iterations`` closed-form updates of :math:`\Theta`, each
followed by a soft threshold.  The threshold of each entry and the quadratic
penalty of each iteration are the outputs of two networks of a few units.
Each batch of ``batch_size`` successive windows trains one such model, without
labels, to minimise the mean over its windows of
:math:`-\log\det\Theta + \langle S, \Theta \rangle`, where :math:`S` is the
correlation matrix of the window.  What to expect:

- **Training length.**  This loss has no sparsity penalty: its minimum is the
  inverse of :math:`S`.  The thresholds of the network shrink the partial
  correlations at first, then less and less.  On the first MoCap trial (four
  channels, default windows), they reach 51 % of their limit after 100 epochs,
  85 % after 1000 and 97 % with the default 2000.  Fewer epochs thus give
  smaller scores, and ``threshold`` must follow.
- **Several change points per transition.**  The sum of partial correlations
  moves while the window slides over a transition, and the score is high where
  this move starts and stops: up to one ``window_size`` before the transition.
  Each of these windows can give a change point.  The allocation algorithm of
  the paper instead marks the points around each such window as a transition,
  so that the marked intervals merge.
- **Changes of mean.**  A shift that leaves the correlations unchanged is seen
  only by the windows that straddle it, where it correlates the channels that
  shift together.
- **Univariate series.**  One channel has no partial correlation.  The summary
  of a window is then the precision of that channel after min-max scaling in
  the window, a fallback that is not in the papers (tGLAD leaves univariate
  series to future work).  It follows the shape of the distribution of the
  values in the window, not their variance: on 20,000 points of white noise,
  with ``window_size=100`` and ``stride=50``, 94 % of the windows reach the
  default ``threshold``.  Prefer another detector for a univariate series.

| **Type:** change point detection
| **Supervision:** fully unsupervised
| **Scope:** multivariate; univariate accepted (fallback summary, see above)
| **Complexity:** :math:`O(d^{3}\,n)` per training epoch
| **Requires:** PyTorch

.. note::

   The tGLAD paper (Imani & Shrivastava, AALTD 2023, Sec. 3.3) reports
   :math:`O(n)` when :math:`d^{3} \ll n`. This counts :math:`d` and the number
   of epochs as constants and assumes the batches run in parallel; the
   sequential cost it derives, :math:`O(d^{3}\,n)` per epoch, is the one above.

Parameters
----------

.. list-table::
   :header-rows: 1
   :widths: 22 10 10 58

   * - Name
     - Type
     - Default
     - Description
   * - ``window_size``
     - int
     - ``512``
     - Time steps per window.
   * - ``stride``
     - int
     - ``128``
     - Step between successive windows; the last one ends with the series.
   * - ``batch_size``
     - int
     - ``8``
     - Successive windows that share one uGLAD model.
   * - ``threshold``
     - float
     - ``0.5``
     - Min window score to trigger a change point.
   * - ``min_spacing``
     - int / None
     - ``None``
     - Min distance between emitted CPs (default: ``stride``).
   * - ``epochs``
     - int
     - ``2000``
     - Training epochs per batch.
   * - ``learning_rate``
     - float
     - ``0.001``
     - Learning rate of Adam.
   * - ``glad_iterations``
     - int
     - ``5``
     - Unrolled GLAD iterations.
   * - ``eval_offset``
     - float
     - ``0.01``
     - Smallest eigenvalue allowed for the correlation matrix of a window; the
       diagonal is raised when it is lower.
   * - ``random_state``
     - int / None
     - ``None``
     - Seed of the initial weights; ``None`` uses 0, so that the detector is
       deterministic by default.
   * - ``verbose``
     - bool
     - ``False``
     - Print the training loss and the runtime.
   * - ``axis``
     - int
     - ``0``
     - Time axis.

Usage
-----

.. code-block:: python

   from tsseg.algorithms import TGLADDetector

   detector = TGLADDetector(window_size=256, stride=64, threshold=0.4)
   change_points = detector.fit_predict(X)

**Implementation:** Written for tsseg in PyTorch and NumPy from the equations
of the three papers below, without the authors' code: the GLAD cell (GLAD,
eq. 6 to 8 and Algorithm 1; network sizes of the uGLAD paper, Section 7.1), the
multitask loss (uGLAD, eq. 5 and 7) and the scores (tGLAD, steps C1 and C2).
Choices the papers leave open: each window enters as a correlation matrix,
which makes the result independent of the unit of each channel; each pair of
channels counts once in the sums, where the paper counts it twice; the initial
weights are drawn by the Xavier uniform rule, with zero biases; the
gradient of the matrix square root is taken in closed form in the eigenbasis.
With constant penalties, the updates reproduce the graphical lasso of
scikit-learn.  Up to version 0.5.3, tsseg bundled the authors' uGLAD solver;
see the :doc:`changelog </changelog>` for what changed.  *Origin: new code.*

**References:**

- Imani & Shrivastava (2023), `Are uGLAD?  Time will tell!
  <https://arxiv.org/abs/2303.11647>`_
- Shrivastava, Chajewska, Abraham & Chen (2022), `uGLAD: Sparse graph recovery
  by optimizing deep unrolled networks <https://arxiv.org/abs/2205.11610>`_
- Shrivastava et al. (2020), `GLAD: Learning sparse graph recovery
  <https://arxiv.org/abs/1906.00271>`_, ICLR

API reference
-------------

.. automodule:: tsseg.algorithms.tglad.detector
   :members:
   :show-inheritance:
   :undoc-members:
