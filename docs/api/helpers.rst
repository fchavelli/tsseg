Helpers
=======

Change points and labels
------------------------

.. autofunction:: tsseg.algorithms.utils.extract_cps

.. autofunction:: tsseg.algorithms.utils.create_state_labels

.. autofunction:: tsseg.metrics.change_point_detection.labels_to_change_points

Guided mode
-----------

.. autofunction:: tsseg.algorithms.utils.set_supervision

.. autodata:: tsseg.algorithms.utils.SUPERVISION_PARAMS

Several channels
----------------

Detectors that work on one channel at a time use these functions to combine
the channels, or the change points found on each.

.. autofunction:: tsseg.algorithms.utils.aggregate_change_points

.. autofunction:: tsseg.algorithms.utils.consensus_change_points

.. autofunction:: tsseg.algorithms.utils.multivariate_l2_norm

Plots
-----

.. autofunction:: tsseg.plotting.plot_segmentation
