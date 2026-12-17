Detectors
=========

``tsseg.algorithms`` exposes 40+ segmentation algorithms behind a common
``fit`` / ``predict`` / ``fit_predict`` API. Every detector inherits from
``tsseg.algorithms.base.BaseSegmenter``, which follows the segmenter API of
`aeon <https://github.com/aeon-toolkit/aeon>`_ (a copy of it: ``tsseg`` does
not depend on aeon for the base class).

.. tip::

   To pick a detector, see :doc:`choosing`: what each one accepts (channels,
   guided mode, online use, optional extra) and what the TSB-SEG benchmark
   recommends.

.. toctree::
   :hidden:

   choosing

Each detector declares its capabilities through tags, read with
``detector.get_tag(name)``:

* ``detector_type`` – ``"change_point_detection"`` or ``"state_detection"``
* ``returns_dense`` – ``True`` when ``predict`` returns change point indices
  (aeon's "dense" format), ``False`` when it returns one state label per time
  point
* ``capability:univariate`` / ``capability:multivariate``
* ``capability:unsupervised`` – ``True`` when the detector runs without being
  told the number of change points or states
* ``capability:semi_supervised`` – ``True`` when that number can be passed to
  the constructor (guided mode, e.g. ``n_cps`` or ``n_states``)
* ``python_dependencies`` – ``None``, or the list of optional modules the
  detector imports (e.g. ``["torch"]``); the detector fails without them
* ``capability:online`` – ``True`` for the online detectors (see
  :ref:`online-detectors`)

The :doc:`interactive taxonomy <../taxonomy>` places the detectors by how they
search for a segmentation and by what makes a segment homogeneous. Below, they
are grouped by task: **change point detection** returns a sorted array of
change point indices (each index is the first point of a new segment; by
convention ``0`` and the series length are left out), **state detection**
returns an array of integer state labels of the same length as the series.

Change point detection
----------------------

.. toctree::
   :maxdepth: 1
   :caption: Change point detection

   amoc
   bagel
   beast
   binseg
   bocd
   bocd_online
   bocpdms
   bottomup
   cachalot
   changefinder
   changefinder_online
   changeforest
   clasp
   class
   dynp
   eagglo
   espresso
   floss
   fluss
   focus
   ggs
   gridcp
   icid
   igts
   kcpd
   klcpd
   l1tf
   mosum
   mssa
   newma
   npfocus
   ocd
   pelt
   prophet
   rulsif
   ruptures
   seeded_binseg
   sst
   tglad
   tire
   tscp2
   window

State detection
---------------

.. toctree::
   :maxdepth: 1
   :caption: State detection

   autoplait
   clap
   e2usd
   gaussian_hmm
   hdp_hsmm
   hidalgo
   hmm
   laplacian
   patss
   snlds
   ticc
   time2state

Baseline
--------

.. toctree::
   :maxdepth: 1
   :caption: Baseline

   random


.. _online-detectors:

Online detectors
----------------

An online detector (tag ``capability:online``, base class
``tsseg.algorithms.base_online.BaseOnlineSegmenter``; for now
:doc:`Bagel <bagel>`, :doc:`BOCD online <bocd_online>`,
:doc:`BOCPDMS <bocpdms>`, :doc:`ChangeFinder online <changefinder_online>`,
:doc:`ClaSS <class>`, :doc:`FLOSS <floss>`, :doc:`FOCuS <focus>`,
:doc:`gridcp <gridcp>`, :doc:`mSSA-CPD <mssa>`, :doc:`NEWMA <newma>`,
:doc:`NP-FOCuS <npfocus>` and :doc:`ocd <ocd>`) also ingests a stream:

* ``update(X)`` takes new points (a scalar, ``k`` univariate points, or a
  ``(k, n_channels)`` block) and returns the change points detected meanwhile
  as *events*, a structured array with the fields ``position`` (first point
  of the new segment, counted from the start of the stream),
  ``detection_time`` (last point ingested when the event was emitted; the
  delay is ``detection_time - position``) and ``score`` (``NaN`` when the
  method has none). Events are final once emitted; any split of a series
  into blocks gives the same events. ``events_`` and ``n_seen_`` hold every
  event and the number of points seen.
* ``predict(X)`` replays a stream on a copy of the detector and returns the
  positions, so the offline metrics and batch pipelines apply unchanged; it
  leaves the stream of the detector untouched.
* ``reset_stream()`` restarts the stream and keeps the fitted state;
  ``fit`` (warm-up or calibration, empty for ClaSS) also restarts it.

Online detectors take no number of change points (``capability:semi_supervised``
is ``False``), and the tag ``online:memory`` (``"constant"``, ``"window"`` or
``"growing"``) describes how their stream state grows, excluding the
``events_`` log. For measured costs and how to budget for retained data, see
:doc:`../guides/detector-resources`.

.. _online-calibration:

Thresholds calibrated on the stream
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Most online detectors model the points of a segment as independent; their
default thresholds are calibrated on white noise. A smooth or autocorrelated
stream (motion capture, sensor data) breaks that model, and a fixed
threshold then gives an alarm at almost every oscillation. FOCuS, NP-FOCuS,
gridcp and Bagel therefore calibrate their threshold on the start of the
stream, as the FOCuS paper does on a training period (Romano et al., 2023,
Section 5): no change is detected on the first ``n_calibration`` points
(300 by default), and the threshold is then ``threshold_factor`` (1.5) times
the largest statistic they reach, never below the given threshold. On white
noise the threshold stays (nearly) the given one; on the nine MoCap trials of
``load_mocap``, gridcp goes from about 90 alarms per true change point to
1.2. The first points of the stream must be free of changes: a change among
them can raise the threshold, so that smaller later changes are missed.
FOCuS, NP-FOCuS and Bagel still report that change once the calibration
ends; gridcp may misplace it, and a large one (tens of standard deviations,
as a step in noise-free synthetic data) can silence it for the rest of the
stream. ``n_calibration=0`` restores the fixed threshold. ChangeFinder
online, mSSA-CPD and NEWMA already set their thresholds on the stream they
monitor.

Conventions
-----------

.. note::

   The ``fit`` signature is ``fit(X, y=None)``. For **unsupervised** algorithms
   ``y`` must be ``None``; passing it is reserved for **semi-supervised** or
   **supervised** detectors that explicitly support it.

   Parameters that used to be inferred from ``y`` (such as ``n_segments`` or
   ``n_states``) must now be passed explicitly to the constructor. Their name
   depends on the detector (``n_cps``, ``n_change_points``, ``n_segments``,
   ``n_states``, ...): see each detector's page, or let
   ``tsseg.algorithms.utils.set_supervision`` set the ones a detector takes,
   from a count or from state labels:

   .. code-block:: python

      from tsseg.algorithms import ClaspDetector
      from tsseg.algorithms.utils import set_supervision

      clasp = set_supervision(ClaspDetector(), n_cps=3)
      clasp.n_change_points, clasp.n_segments  # (3, 4)
      set_supervision(ClaspDetector(), y)  # the counts of the labels y

See :doc:`../guides/contributing` for the full detector-side contract (tags,
output shapes and the estimator-check test suite that every algorithm in
``__all__`` must pass).
