API reference
=============

Every public class and function of ``tsseg``, with a link to its description.
:doc:`../guides/getting-started` shows how they fit together.

.. toctree::
   :hidden:

   base
   helpers
   parameters

Detectors
---------

All detectors are imported from ``tsseg.algorithms`` and share the methods of
:class:`~tsseg.algorithms.base.BaseSegmenter` (``fit``, ``predict``,
``fit_predict``); the online ones add those of
:class:`~tsseg.algorithms.base_online.BaseOnlineSegmenter` (``update``,
``reset_stream``). :doc:`../detectors/choosing` compares what they accept, and
:func:`tsseg.list_detectors` selects them by what they accept.

Offline change point detection
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. tsseg-detectors:: change_point_detection

State detection
~~~~~~~~~~~~~~~

.. tsseg-detectors:: state_detection

Online change point detection
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. tsseg-detectors:: online

Base classes and events
-----------------------

.. autosummary::
   :nosignatures:

   ~tsseg.algorithms.base.BaseSegmenter
   ~tsseg.algorithms.base_online.BaseOnlineSegmenter
   ~tsseg.algorithms.base_online.make_events
   ~tsseg.algorithms.base_online.EVENT_DTYPE

Helpers
-------

.. autosummary::
   :nosignatures:

   ~tsseg.list_detectors
   ~tsseg.algorithms.utils.extract_cps
   ~tsseg.algorithms.utils.create_state_labels
   ~tsseg.metrics.change_point_detection.labels_to_change_points
   ~tsseg.algorithms.utils.set_supervision
   ~tsseg.algorithms.utils.SUPERVISION_PARAMS
   ~tsseg.algorithms.utils.aggregate_change_points
   ~tsseg.algorithms.utils.consensus_change_points
   ~tsseg.algorithms.utils.multivariate_l2_norm

Metrics
-------

:doc:`../evaluation` explains the metrics and illustrates them.

.. autosummary::
   :nosignatures:

   ~tsseg.metrics.F1Score
   ~tsseg.metrics.Covering
   ~tsseg.metrics.BidirectionalCovering
   ~tsseg.metrics.HausdorffDistance
   ~tsseg.metrics.GaussianF1Score
   ~tsseg.metrics.OnlineF1Score
   ~tsseg.metrics.AdjustedRandIndex
   ~tsseg.metrics.AdjustedMutualInformation
   ~tsseg.metrics.NormalizedMutualInformation
   ~tsseg.metrics.WeightedAdjustedRandIndex
   ~tsseg.metrics.WeightedNormalizedMutualInformation
   ~tsseg.metrics.StateMatchingScore
   ~tsseg.metrics.scored_islands
   ~tsseg.metrics.BaseMetric

Data
----

.. autosummary::
   :nosignatures:

   ~tsseg.data.datasets.load_mocap
   ~tsseg.data.synthetic.make_synthetic_series

Plots
-----

.. autosummary::
   :nosignatures:

   ~tsseg.plotting.plot_segmentation

Writing a detector
------------------

:doc:`../guides/contributing` describes the contract. A detector declares its
hyperparameters with the objects of :doc:`parameters`.

.. autosummary::
   :nosignatures:

   ~tsseg.testing.check_segmenter
   ~tsseg.algorithms.param_schema.ParamDef
   ~tsseg.algorithms.param_schema.get_parameter_schema
   ~tsseg.algorithms.param_schema.validate_params
   ~tsseg.algorithms.param_schema.get_ui_hints
