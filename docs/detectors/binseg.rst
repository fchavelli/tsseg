BinSeg
======

Binary Segmentation (BinSeg) – fast sequential change point detection.

Description
-----------

Binary segmentation is a greedy, top-down procedure: it first detects a single
change point in the full signal, then splits the series at that point and
repeats the operation on each sub-signal until a stopping criterion is met.

The benefits include low complexity – :math:`O(C\,n\log n)` where *n* is the
number of samples and *C* the cost of evaluating the cost function on one
sub-signal – and the ability to work whether the number of regimes is known
beforehand or not.

| **Type:** change point detection
| **Supervision:** unsupervised or semi-supervised
| **Scope:** univariate and multivariate
| **Complexity:** :math:`O(C\,n\log n)`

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
     - Number of change points.  When given, ``penalty`` and ``epsilon`` are
       ignored, with a ``UserWarning`` for each one also given.  When ``None``,
       uses ``penalty`` or ``epsilon``.
   * - ``model``
     - str
     - ``"l2"``
     - Ruptures cost model (``"l2"``, ``"l1"``, ``"rbf"``, ``"linear"``, ``"normal"``, ``"cosine"``).
   * - ``min_size``
     - int
     - ``2``
     - Minimum segment length.
   * - ``jump``
     - int
     - ``5``
     - Sub-sampling factor for candidate breakpoints.
   * - ``penalty``
     - float / None
     - ``None``
     - Penalty value, used only when ``n_cps`` is ``None``; then mutually
       exclusive with ``epsilon``.  Must be strictly positive when used.
       ``None``, when neither ``n_cps`` nor ``epsilon`` is given, is 10 on
       the scale of ``pen_scale="bic"``.
   * - ``pen_scale``
     - str / None
     - ``None``
     - ``"bic"``: ``penalty`` is a coefficient on :math:`\log(n)\,u`, *u* the cost
       of one sample of the whole signal: *d* for ``"l2"`` on unit-variance
       channels (the BIC penalty of one more segment), the mean absolute
       deviation for ``"l1"``, 1 for the kernel costs,
       :math:`d(d+3)/2` for ``"normal"`` (its BIC parameter count). One value then applies
       across lengths, dimensions and costs.
   * - ``epsilon``
     - float / None
     - ``None``
     - Reconstruction-error tolerance, used only when ``n_cps`` and ``penalty``
       are ``None``.  Must be strictly positive when used.
   * - ``custom_cost``
     - BaseCost / None
     - ``None``
     - Pre-instantiated ruptures cost object.
   * - ``cost_params``
     - dict / None
     - ``None``
     - Additional keyword arguments forwarded to the cost factory.
   * - ``backend``
     - str
     - ``"auto"``
     - Backend of the ``"l1"``, ``"l2"``, ``"rbf"`` and ``"cosine"`` costs:
       ``"auto"`` uses numba when it is installed (the kernel costs then in
       O(n) memory, without the :math:`n \times n` Gram matrix); ``"numba"``
       and ``"python"`` force either. Same segmentation on both paths.
   * - ``axis``
     - int
     - ``0``
     - Axis representing time.

Usage
-----

.. code-block:: python

   from tsseg.algorithms import BinSegDetector

   detector = BinSegDetector(model="l2", n_cps=3)
   change_points = detector.fit_predict(X)

   # Unknown number of change points: the default penalty adapts to the
   # length and units of the series; change its coefficient if needed
   detector = BinSegDetector(penalty=10, pen_scale="bic")
   change_points = detector.fit_predict(X)

**Implementation:** Vendored from ruptures v1.1.8.  BSD 2-Clause.  With the
``"l1"``, ``"l2"``, ``"rbf"`` or ``"cosine"`` cost and numba installed, the best
split of a segment comes from one sweep from each end, in :math:`O(n)`
(``"l2"``), :math:`O(n \log n)` (``"l1"``) or :math:`O(n^2)` (kernels) instead
of two cost evaluations per candidate, and the kernel costs without the
:math:`n \times n` Gram matrix. Gains closer than :math:`10^{-9}` of the
segments' costs are tied: the last change point of a segment and the first
segment win, on both backends.

**Reference:** Bai (1997), Econometric Theory; Fryzlewicz (2014), The Annals of
Statistics.

API reference
-------------

.. autoclass:: tsseg.algorithms.BinSegDetector
   :members:
   :show-inheritance:
