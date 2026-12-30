Detectors
=========

``tsseg.algorithms`` exposes 40+ segmentation algorithms behind a common
``fit`` / ``predict`` / ``fit_predict`` API. Every detector inherits from
:class:`tsseg.algorithms.base.BaseSegmenter`, which follows the segmenter API of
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
* ``capability:non_guided`` – ``True`` when the detector runs without being
  told the number of change points or states
* ``capability:guided`` – ``True`` when that number can be passed to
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
   laplacian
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
:class:`tsseg.algorithms.base_online.BaseOnlineSegmenter`; for now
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

Online detectors take no number of change points (``capability:guided``
is ``False``), and the tag ``online:memory`` (``"constant"``, ``"window"`` or
``"growing"``) describes how their stream state grows, excluding the
``events_`` log, which takes 24 bytes per event, plus at most as much spare
capacity, and grows with every alarm. Appending events takes amortized
constant time per event as long as ``events_`` is not read. A read and the
next append can each copy the whole log, so reading ``events_`` after every
event makes the total cost quadratic: on a long stream, consume the events
returned by ``update`` and read ``events_`` only for the full history.

.. _online-calibration:

Thresholds calibrated on the stream
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Many online detectors model the points of a segment as independent. A
threshold chosen on independent noise can give many more alarms on smooth
or autocorrelated streams. FOCuS, NP-FOCuS, gridcp and Bagel calibrate on
the start of the stream, following the training-period rule in the FOCuS
paper (Romano et al., 2023, Section 5). They suppress alarms on the first
``n_calibration`` points (300 by default) and then set the threshold to
``threshold_factor`` (1.5) times the largest statistic they reach, with
the configured threshold as a floor: change ``threshold_factor`` rather than
the threshold when the calibrated one is higher. The attribute ``threshold_``
(``threshold_sum_`` and ``threshold_max_`` for NP-FOCuS, which calibrates each
one on its own statistic) is the threshold in use.
On the nine MoCap trials of ``load_mocap``, gridcp goes from about 90 alarms
per true change point to 1.2. A change among the first points
would raise the threshold and mute the detector. When cutting the period at
the change at least halves the largest statistic, the two sides set the
threshold instead. With several changes in the period, or a change in an
oscillating stream, the threshold can stay high, and smaller later changes are
missed: lower ``n_calibration`` when segments are shorter than about 150
points. FOCuS, NP-FOCuS and Bagel report the change of the period once it
ends; gridcp may misplace it. ``n_calibration=0`` restores the fixed
threshold. ChangeFinder
online, mSSA-CPD and NEWMA already set their thresholds on the stream they
monitor.

.. _online-threshold:

Choosing an alarm threshold
~~~~~~~~~~~~~~~~~~~~~~~~~~~

A threshold trades false alarms against delay. On three channels of white
noise, with a fixed threshold (``n_calibration=0``), raising the threshold
of FOCuS from 20 to 30 cut the streams with a false alarm within 1,000
points from 305 to 5 out of 500. On a mean shift of half a standard
deviation, it raised the median delay from 18 to 32 points, and the changes
detected within 64 points went from 487 to 475 out of 500. To set a
threshold for an application:

#. Collect change-free stretches of the stream to monitor, with its own
   autocorrelation, channel scales and preprocessing, and the same startup
   period (``n_calibration`` or warm-up) as in use.
#. Fix the horizon (the number of monitored points) and the false-alarm
   budget as the probability of at least one alarm over that horizon. The
   fraction of flagged points and the number of alarms per hour answer other
   questions.
#. Pick the smallest threshold within the budget on one set of stretches,
   then check it on separate ones, as well as the delay and the missed
   changes on the smallest changes that matter.

Thresholds do not carry over from simulated white noise. For FOCuS on one
channel, after a 512-point calibration, a threshold that raised an alarm on
3.6% of white-noise streams of 1,024 points did so on 25% of the streams
with AR(1) noise (coefficient 0.6) and on 51% with Student-t noise (3
degrees of freedom).

Conventions
-----------

.. note::

   The ``fit`` signature is ``fit(X, y=None)``, as in scikit-learn. No detector
   learns from ``y``: leave it out.

   In guided mode, the number of change points or states goes to the
   constructor. The name of the parameter depends on the detector (``n_cps``,
   ``n_change_points``, ``n_segments``, ``n_states``, ...): see each detector's page, or let
   :func:`tsseg.algorithms.utils.set_supervision` set the ones a detector takes,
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
