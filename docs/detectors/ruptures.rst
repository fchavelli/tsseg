Ruptures (vendored)
===================

Lightweight subset of ruptures v1.1.8 used by BinSeg, BottomUp, DynP, KCPD, PELT,
Window. Contains base classes, cost functions, utilities and detection algorithms.
Not a detector itself. ``BottomUp`` has the speed-up of ruptures v1.1.9
(`PR #309 <https://github.com/deepcharles/ruptures/pull/309>`_); later releases,
up to v1.1.10, change no code.

The solvers have a numba backend (``ruptures.accel``, ``backend="auto"`` when
numba is installed) for the ``l1``, ``l2``, ``rbf`` and ``cosine`` costs: the
kernel costs never build the :math:`n \times n` Gram matrix, and both backends
return the same segmentation.

With ``model="linear"``, the first channel is the response and the other
channels are the regressors. Include a column of ones to fit an intercept.
The segment cost is the residual sum of squares, including for rank-deficient
designs and segments with no more observations than regressors.

**Implementation:** Vendored from `ruptures <https://github.com/deepcharles/ruptures>`_.
BSD 2-Clause.
