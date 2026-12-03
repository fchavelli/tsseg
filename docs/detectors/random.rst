Random (baseline)
=================

Random – baseline detector for benchmarking.

Description
-----------

Draws uniformly random change-point positions and assigns random state labels
to the resulting segments. Returns one state label per time point, for use as
a benchmark baseline and for pipeline testing.

Two modes of operation:

- **Unsupervised** (``semi_supervised=False``, the default) – draws both counts
  at random; ``n_change_points`` and ``n_states`` are ignored.
- **Semi-supervised** (``semi_supervised=True``) – requires both
  ``n_change_points`` and ``n_states``; randomises locations and labels while
  using the supplied counts. ``n_states`` is the number of available state
  labels; not all of them need to occur.

| **Type:** state detection
| **Supervision:** unsupervised or semi-supervised
| **Scope:** univariate and multivariate
| **Complexity:** :math:`O(n)`

Parameters
----------

.. list-table::
   :header-rows: 1
   :widths: 22 10 10 58

   * - Name
     - Type
     - Default
     - Description
   * - ``semi_supervised``
     - bool
     - ``False``
     - Enable semi-supervised mode; requires both count parameters below.
   * - ``n_change_points``
     - int / None
     - ``None``
     - Number of change points, used only with ``semi_supervised=True``;
       from 0 to ``n - 1`` for a series of length ``n``.
   * - ``n_states``
     - int / None
     - ``None``
     - Number of available state labels, used only with
       ``semi_supervised=True``; at least 2 when there is a change point,
       otherwise at least 1. Not every state is guaranteed to occur.
   * - ``random_state``
     - int / None
     - ``None``
     - Random seed for reproducibility.

   * - ``axis``
     - int
     - ``0``
     - Time axis (rows with ``0``, columns with ``1``).

Usage
-----

For five change points, enable semi-supervised mode and supply both counts:

.. code-block:: python

   import numpy as np
   from tsseg.algorithms import RandomDetector

   X = np.zeros((100, 2))
   detector = RandomDetector(
       semi_supervised=True,
       n_change_points=5,
       n_states=3,
       random_state=42,
   )
   labels = detector.fit_predict(X)
   assert labels.shape == (100,)
   assert detector.breakpoints_.size == 5

To let the detector draw both counts, omit the guidance parameters:

.. code-block:: python

   detector = RandomDetector(random_state=42)
   labels = detector.fit_predict(X)

Both modes return state labels. Inspect ``breakpoints_`` for the sampled
change-point indices, or ``n_change_points_drawn_`` and ``n_states_drawn_`` for
the counts used by the most recent segmentation. A fixed ``random_state``
reproduces the segmentation when fitting a series of the same length.

**Implementation:** *Origin: new code.*

**Reference:** none.

API reference
-------------

.. automodule:: tsseg.algorithms.random.detector
   :members:
   :show-inheritance:
   :undoc-members:
