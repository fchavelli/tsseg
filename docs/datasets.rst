Datasets
========

``tsseg`` ships one small dataset, used in the examples and tests, and works
with any series given as ``(X, y)`` arrays. The benchmark datasets of the
paper (TSSB, UTSA, SKAB, ...) are not bundled.

Built-in dataset
----------------

``load_mocap`` loads one of the 9 trials of subject 86 of the
`CMU Graphics Lab Motion Capture Database <https://mocap.cs.cmu.edu/>`_
(4 channels: left and right arms and legs), with one activity label per time
point. It returns a tuple ``(X, y)``:

* ``X`` – a 2-D array of shape ``(n_timepoints, n_channels)``
* ``y`` – an integer array of state labels aligned with ``X``

Example:

.. code-block:: python

   from tsseg.data.datasets import load_mocap

   X, y = load_mocap(trial=0)  # an index in 0..8, or a trial ID such as "07"
   print(X.shape, y.shape)  # (4579, 4) (4579,)

The ground truth is given as state labels. The change points are the indices
where the label changes, given by :func:`tsseg.algorithms.utils.extract_cps`
(without ``0`` and the series length, like the output of the change point
detectors):

.. code-block:: python

   from tsseg.algorithms.utils import extract_cps

   change_points = extract_cps(y)

The installed dataset includes CMU's recording terms and requested acknowledgement
in ``tsseg/data/mocap/NOTICE.txt``. CMU permits redistribution, including use in
sold products, and prohibits direct resale of the recordings, including
converted versions. Eight trials' labels match the Time2State evaluation
table. In trial ``03``, the end index for label ``4`` is ``5455`` in the
bundled CSV and ``5372`` in the upstream table. The original annotation rights
are under review. See the `Time2State label table
<https://github.com/Lab-ANT/Time2State/blob/fccb11cd00d7f427e673c5237b19fce6adeee103/experiments/exp_of_Time2State.py#L25-L33>`_,
`CMU terms
<https://mocap.cs.cmu.edu/>`_ and `redistribution FAQ
<https://mocap.cs.cmu.edu/faqs.php>`_.

Your own data
-------------

Detectors take a NumPy array of shape ``(n_timepoints,)`` or
``(n_timepoints, n_channels)``, a ``pandas.Series`` or a
``pandas.DataFrame`` (one column per channel). If your annotations are
change points, turn them into state labels (one segment, one label) to
evaluate state detectors:

.. code-block:: python

   import numpy as np

   n_timepoints, change_points = 1000, [300, 700]
   y = np.zeros(n_timepoints, dtype=int)
   for label, start in enumerate(change_points, start=1):
       y[start:] = label

For large datasets, prefer storing them in an external location and provide a
lazy loader to avoid shipping them inside the package.

Synthetic series
----------------

:func:`tsseg.data.synthetic.make_synthetic_series` generates small, seeded
series with a known change in level, variance, slope, waveform shape or
cross-channel dependence. It can also generate an A-B-A recurrence or a
stationary no-change series. Each call returns an ``(X, y)`` pair in the same
layout as ``load_mocap`` and works offline.

.. code-block:: python

   from tsseg.algorithms.utils import extract_cps
   from tsseg.data.synthetic import make_synthetic_series

   X, y = make_synthetic_series(
       "recurrence", segment_lengths=(60, 80, 55), n_channels=2, random_state=7
   )
   change_points = extract_cps(y)  # array([60, 140])
   assert y[0] == y[-1] == 0  # the first and last segments share state A

Lengths set the exact boundary spacing. The ground truth comes from the
generating model, so a noisy or short segment can be hard to detect. Keep the
seed, arguments and NumPy version when recording results on generated series.

API reference
-------------

.. automodule:: tsseg.data.datasets
   :members:
   :show-inheritance:
   :undoc-members:

.. autofunction:: tsseg.data.synthetic.make_synthetic_series
