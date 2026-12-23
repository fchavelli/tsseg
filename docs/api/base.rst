Base classes and events
=======================

Every detector of ``tsseg.algorithms`` is a
:class:`~tsseg.algorithms.base.BaseSegmenter`, itself a scikit-learn estimator:
``get_params`` and ``set_params`` read and change its constructor parameters.

.. autoclass:: tsseg.algorithms.base.BaseSegmenter
   :members:
   :inherited-members: BaseEstimator
   :show-inheritance:

Online detectors
----------------

:ref:`online-detectors` describes how they are used.

.. autoclass:: tsseg.algorithms.base_online.BaseOnlineSegmenter
   :members:
   :show-inheritance:

.. autodata:: tsseg.algorithms.base_online.EVENT_DTYPE
   :no-value:

.. autofunction:: tsseg.algorithms.base_online.make_events

Parent classes
--------------

``BaseSegmenter`` takes these two from `aeon
<https://github.com/aeon-toolkit/aeon>`_. Their public methods are described
with it above.

.. autoclass:: tsseg.algorithms.base.BaseSeriesEstimator
   :show-inheritance:

.. autoclass:: tsseg.algorithms.base.BaseAeonEstimator
   :show-inheritance:
