Evaluation
==========

The :mod:`tsseg.metrics` namespace provides classes implementing common
segmentation quality measures. Every metric inherits from
:class:`~tsseg.metrics.BaseMetric` and shares the same ``compute(y_true, y_pred)``
contract: it returns a dictionary with at least a ``"score"`` key (calling the
metric object directly is a shortcut for ``compute``).

Which metric to use
-------------------

.. list-table::
   :header-rows: 1
   :widths: 44 24 32

   * - Question
     - Metric
     - Prediction
   * - Are the changes found, within a tolerance?
     - ``F1Score``, ``GaussianF1Score``
     - change points
   * - Are the segments right, without a tolerance to choose?
     - ``Covering``, ``BidirectionalCovering``
     - change points
   * - How far is the worst error?
     - ``HausdorffDistance``
     - change points
   * - Does each alarm come soon enough?
     - ``OnlineF1Score``
     - events of an online detector
   * - Do the two labellings agree, whatever the position of the errors?
     - ARI, AMI, NMI
     - states
   * - The same, with less weight on errors near a boundary?
     - WARI, WNMI
     - states
   * - Which kind of errors are there?
     - ``StateMatchingScore`` (SMS)
     - states

For a single number per task, ``BidirectionalCovering`` needs no tolerance and
penalises missed and spurious changes alike. For states, ARI is the most common
score, and SMS also tells which errors were made.

Usage
-----

.. code-block:: python

   from tsseg.algorithms import PeltDetector
   from tsseg.algorithms.utils import extract_cps
   from tsseg.data.datasets import load_mocap
   from tsseg.metrics import F1Score, StateMatchingScore

   X, y = load_mocap(trial=0)

   # Change point evaluation: indices without 0 and n on both sides
   y_pred_cps = PeltDetector(pen_scale="bic").fit_predict(X)
   f1 = F1Score(margin=0.01)  # a float margin is a fraction of n_timepoints
   result = f1.compute(extract_cps(y), y_pred_cps, n_timepoints=len(y))
   print(result["score"], result["precision"], result["recall"])

   # State detection evaluation: one label per time point
   sms = StateMatchingScore()
   result = sms.compute(y, y)
   print(result["score"])  # 1.0

Change point metrics
--------------------

These metrics compare change point positions. Position ``i`` is the first
sample of the new segment. Pass the observed sample count along the series'
time axis as ``n_timepoints=n``, even when scoring only part of the series.
Sparse inputs use integer-valued coordinates in ``[0, n]``. The optional
markers ``0`` and ``n`` delimit the series, and positions ``1`` through
``n - 1`` identify changes. Use an empty list for a series without an
interior change. With a positive explicit length and two empty lists,
``F1Score``, ``GaussianF1Score``, ``Covering`` and
``BidirectionalCovering`` give 1.0. ``HausdorffDistance`` gives infinity
whenever either set has no change point to compare.

With ``convert_labels_to_segments=True``, pass two one-dimensional label
sequences of the same length. Their transitions determine the change points.
You can omit ``n_timepoints`` in this mode because the labels supply the
length.

Repeated interior coordinates count toward precision and recall for both F1
variants. ``F1Score`` can match each predicted coordinate once, so additional
predictions at that coordinate count as false positives. Covering,
Bidirectional Covering and Hausdorff give the same score with or without
duplicates. Use one coordinate per true change when preparing references.

The figures below score one prediction, on a series of 1,000 points with true
change points at 300, 600 and 800 and predicted ones at 320, 450 and 790. The
scores they show are computed by the metrics when the documentation is built.

F1 score
~~~~~~~~

``F1Score`` matches each true change point with the closest predicted one
within ``margin`` points (a float is a fraction of the series length), each
prediction being matched at most once. Precision is the share of matched
predictions, recall the share of matched true change points.

.. tsseg-metric-figure:: f1

Gaussian F1 score
~~~~~~~~~~~~~~~~~

``GaussianF1Score`` replaces the window by a Gaussian reward of width
:math:`\sigma` = ``sigma_fraction`` · n around each true change point (1 % of
the length by default; 2.5 % in the figure). A prediction earns the height of
the curve at its position, so a close miss keeps partial credit. Predictions
and true change points are paired one to one so that the total reward is
maximal. Precision and recall divide that reward by the number of predictions
and of true change points.

.. tsseg-metric-figure:: gaussian_f1

Hausdorff distance
~~~~~~~~~~~~~~~~~~

``HausdorffDistance`` is the largest distance, in points, from a change point
of either set to the nearest change point of the other set (lower is better).
A single missed or spurious change point is enough to make it large.

.. tsseg-metric-figure:: hausdorff

Covering
~~~~~~~~

``Covering`` scores segments rather than change points: each true segment takes
its best intersection over union (IoU) with a predicted segment, and the
average is weighted by the length of the true segments.
``BidirectionalCovering`` also covers the predicted segments by the true ones
and combines the two directions (harmonic mean by default).

.. tsseg-metric-figure:: covering

.. currentmodule:: tsseg.metrics

.. autosummary::
   :toctree: _autogen
   :nosignatures:

   F1Score
   Covering
   HausdorffDistance
   GaussianF1Score
   BidirectionalCovering

.. _online-metrics:

Online detection metrics
------------------------

``OnlineF1Score(max_delay=D)`` scores the event log emitted by an online
detector. Pass true change point indices without ``0`` or ``n``, the
structured ``EVENT_DTYPE`` array (typically ``detector.events_``), and the
observed length explicitly as ``n_timepoints=n``.
True changes and estimated positions must each be strictly increasing.
Distinct estimated positions may have the same detection time.

For each true change :math:`c_i`, only the first event emitted at a time
:math:`\tau` satisfying :math:`c_i \leq \tau < \min(c_i+D, c_{i+1})` counts
as a true positive. The final change has no next-change bound. Other events
are false alarms: an alarm before a change earns no credit for that change,
and a duplicate alarm remains a false positive. Ties in detection time retain
the event log's order. Estimated positions and event scores do not affect
matching; scores may be NaN. All indices are zero-based.

The returned ``score`` is F1@D, alongside ``precision``, ``recall``,
``mean_delay``, ``median_delay``, ``false_alarms_per_10000`` and
``mean_localization_error``. Delays use :math:`\tau-c_i`; localization uses
:math:`|p-c_i|`, both in points and only over matches. With no matches, these
summaries are NaN. With no changes and no events, F1, precision and recall are
1; if just one is empty, all three are 0. False alarms are divided by the
whole observed length, including warm-up.

.. code-block:: python

   from tsseg.algorithms.base_online import make_events
   from tsseg.metrics import OnlineF1Score

   events = make_events([9, 19, 29], [12, 23, 36])
   result = OnlineF1Score(max_delay=5).compute(
       [10, 20, 30], events, n_timepoints=100
   )
   # The third event misses its deadline at 35.
   # score=2/3, mean_delay=2.5, median_delay=2.5,
   # false_alarms_per_10000=100, mean_localization_error=1.

The offline and online scores reward different things. Below, the first
log places both changes exactly but raises each alarm 15 points late; the
second places them two points off and raises the alarm three points after
the change. With a one-point margin, ``F1Score`` prefers the first; with a
five-point deadline, ``OnlineF1Score`` prefers the second:

.. code-block:: python

   from tsseg.metrics import F1Score

   exact_late = make_events([40, 80], [55, 95])
   near_prompt = make_events([42, 82], [43, 83])
   for log in (exact_late, near_prompt):
       offline = F1Score(margin=1).compute([40, 80], log["position"], n_timepoints=120)
       online = OnlineF1Score(max_delay=5).compute([40, 80], log, n_timepoints=120)
       print(offline["score"], online["score"])
   # 1.0 0.0
   # 0.0 1.0

After streaming with ``detector.update(X)``, the same call accepts
``detector.events_`` and ``n_timepoints=detector.n_seen_``. A batch
``predict(X)`` returns positions only: it can be scored with the offline
metrics above, while online delay evaluation requires the event log.

Choose ``D`` for the application's allowed response time. Its upper bound
is excluded, so ``D=1`` requires detection exactly at the change. Average run
length without a change and worst-case delay require controlled simulations;
they are not estimated here from labelled series.

.. autosummary::
   :toctree: _autogen
   :nosignatures:

   OnlineF1Score

State detection metrics
-----------------------

These metrics compare two one-dimensional label arrays of equal length, with
one label per sample. Repeated labels retain their state membership across
disjoint segments. Predicted states are compared with the true ones up to a
renaming. The figures use a series of 1,000 points in states A, B, A and C.

ARI, AMI and NMI
~~~~~~~~~~~~~~~~

The clustering scores of scikit-learn: the Adjusted Rand Index counts the pairs
of time points that both labelings put in the same state or in different
states, adjusted for chance; the Normalized and Adjusted Mutual Information
measure how much one labeling tells about the other, AMI being adjusted for
chance. They ignore time: every point counts the same, wherever it is.

.. tsseg-metric-figure:: permutation

WARI and WNMI
~~~~~~~~~~~~~

``WeightedAdjustedRandIndex`` and ``WeightedNormalizedMutualInformation``
weight each time point by :math:`1 + \alpha d`, where *d* is its distance to
the nearest true boundary and :math:`\alpha` = 0.1 by default. A boundary
placed a little late costs less than the same number of wrong points inside a
segment.

.. tsseg-metric-figure:: weighted

State Matching Score
~~~~~~~~~~~~~~~~~~~~

``StateMatchingScore`` (SMS) first maps the predicted states to the true ones
with the Hungarian algorithm. Each run of wrong points with the same predicted
label is an error segment, typed by what it covers: a **delay** continues the
neighbouring state (a boundary placed late or early), an **isolation** is a
spurious state inside one true segment, a **transition** covers one true
boundary and a **missing** error covers several, so that a whole true segment
is lost. The score is :math:`1 - (L + P) / n`, with *L* the number of wrong
points and *P* their penalties, weighted by type (``weights``); isolations and
transitions are also weighted by their distance to the nearest true boundary.

.. tsseg-metric-figure:: sms

.. autosummary::
   :toctree: _autogen
   :nosignatures:

   AdjustedRandIndex
   AdjustedMutualInformation
   NormalizedMutualInformation
   WeightedAdjustedRandIndex
   WeightedNormalizedMutualInformation
   StateMatchingScore

Partially annotated references
------------------------------

A reference may leave points without a usable label: missing truth (often
coded ``-1``), labels the provider marks as unknown, or classes that are not
scored, such as a background of unannotated activities. Deleting these points
before scoring would join unrelated intervals and create transitions that no
annotator saw. The metrics instead take ``scored_intervals``, the half-open
intervals ``[a, b)`` of the points to score, in original coordinates; the
series keeps its length and the prediction is never cut.
:func:`~tsseg.metrics.scored_islands` derives them from a label sequence.

* **ARI, AMI, NMI**: the score of the scored points.
* **WARI, WNMI**: the distances that weight the points are measured in
  original coordinates, to the true changes inside each interval and to its
  edges, before the other points are left out.
* **SMS** (masked SMS): one Hungarian mapping, fitted on the scored points and
  applied to all; error segments stop at the edges of the intervals, where
  neighbours count as absent; the edges anchor the boundary distance without
  being true boundaries; losses are divided by the number of scored points.
  The output adds ``n_scored`` and ``n_total``.
* **F1**: an interval ``[a, b)`` judges the change points ``a + 1`` to
  ``b - 1``. True and predicted change points elsewhere count for nothing,
  and a match never crosses a gap, even within the margin.
* **Covering, BiC**: true and predicted segments are clipped to each interval
  of at least two points and matched inside it; the coverings are weighted by
  the scored duration.

Interval endpoints must be integer-valued. A reference without a scored
sample raises ``ValueError``. Masked change point metrics also require at
least one interval with two samples, even when the mask covers the whole
series. With enough support, a full-series mask gives the plain score.
Distances and segment overlaps are computed within each scored interval.
A fractional F1 margin still uses the full series length, so extending an
unscored gap can change the tolerance. Gaussian F1, Hausdorff distance and
Online F1 require unmasked evaluation.

.. code-block:: python

   import numpy as np
   from tsseg.metrics import F1Score, StateMatchingScore, scored_islands

   y_true = np.array([0, 0, 0, -1, -1, 1, 1, 1])  # -1: no reference
   y_pred = np.array([0, 0, 0, 0, 1, 1, 1, 1])
   support = scored_islands(y_true, unscored=[-1])  # [(0, 3), (5, 8)]
   StateMatchingScore().compute(y_true, y_pred, scored_intervals=support)
   # {'score': 1.0, 'n_scored': 6, 'n_total': 8}

   # Change points: the prediction at 4 lies in the gap and counts for nothing.
   # (For change points, background classes stay in the support: their edges
   # are true change points. Only the points of unknown truth are left out.)
   F1Score(margin=1).compute(
       [2], [2, 4], n_timepoints=8, scored_intervals=support
   )["score"]  # 1.0

.. autosummary::
   :toctree: _autogen
   :nosignatures:

   scored_islands

Scores computed without the series length
-----------------------------------------

The length-dependent metrics still accept sparse inputs with an inferred
length and emit a ``UserWarning`` so existing results can be reproduced.
The legacy paths use the following coordinates.

* ``F1Score`` reads the last element of ``y_true``.
* ``GaussianF1Score`` reads the largest element of ``y_true``.
* ``Covering`` and ``BidirectionalCovering`` read the largest value in either
  input.

Recompute scores from these calls if the inferred length differs from the
observed length or is unknown. For example, on a 1,000-sample series with
reference positions ``[300, 700]`` and predicted positions ``[300]``,
all four inference paths return 1.0. With ``n_timepoints=1000``, F1
(``margin=5``) and Gaussian F1 return about 0.667, Covering 0.657, and
Bidirectional Covering 0.678. A smaller inferred length can also shrink a
fractional F1 margin or the default Gaussian width and shorten the segments
used for covering. Legacy Covering returns 0.0 for two empty lists without
a length.

``HausdorffDistance`` with sparse inputs and no length compares the supplied
sets directly, including any endpoint markers. It issues no inference
warning. If earlier inputs included markers, rescore with ``n_timepoints``
to compare only interior positions. On the same series,
``[0, 300, 700, 1000]`` versus ``[0, 300, 1000]`` gives 300 in the
raw set comparison and 400 with the explicit length.

Recompute older raw Hausdorff scores obtained from unsigned integer arrays.
Unsigned subtraction could wrap, and mixed signed and unsigned 64-bit
coordinates could lose precision before subtraction. For example, the
distance between ``uint8`` arrays ``[2]`` and ``[3]`` is 1. The previous raw
calculation returned 255 in that order.

Base protocol
-------------

.. autoclass:: tsseg.metrics.BaseMetric
   :members:
   :show-inheritance:

See :doc:`guides/getting-started` for end-to-end examples that combine
detectors and metrics.

.. toctree::
   :maxdepth: 1

   guides/recording-evaluation
