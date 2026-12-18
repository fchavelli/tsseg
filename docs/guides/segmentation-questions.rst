Three questions for a time series
=================================

A series can change at several points, return to an earlier state, or need to
trigger a timely alarm. The examples use one synthetic A–B–A series and run
with a core install of this source revision (``python -m pip install .``).

Where did the series change?
----------------------------

With the entire recording available, PELT estimates the start of each new
segment. The indices are zero-based and omit the start and end of the recording.
Here the signal has three consecutive 40-point segments with means near −3,
+3 and −3. :doc:`PELT detector <../detectors/pelt>`

.. code-block:: pycon

   >>> import numpy as np
   >>> from tsseg.algorithms import PeltDetector
   >>> from tsseg.algorithms.utils import extract_cps
   >>> labels = np.repeat([0, 1, 0], 40)
   >>> X = np.where(labels == 0, -3.0, 3.0) + np.tile([-0.15, 0.1, -0.05, 0.1], 30)
   >>> true_cps = extract_cps(labels)
   >>> cps = PeltDetector(model="l2", pen_scale="bic", jump=1).fit_predict(X)
   >>> cps.tolist()
   [40, 80]

Which state did the series return to?
-------------------------------------

The first and last segments share state A. A Gaussian hidden Markov model
configured with two states assigns a state label to every point. The state
count guides the model, and the reference labels are used for scoring.
:doc:`Gaussian HMM detector <../detectors/gaussian_hmm>`

.. code-block:: pycon

   >>> from tsseg.algorithms import GaussianHMMDetector
   >>> from tsseg.metrics import AdjustedRandIndex
   >>> states = GaussianHMMDetector(n_states=2, random_state=0).fit_predict(X)
   >>> states[[0, 40, 80]].tolist()
   [0, 1, 0]
   >>> ari = AdjustedRandIndex()
   >>> ari.compute(labels, states)["score"]
   1.0

A three-state A–B–C labelling would have the same two boundaries. The adjusted
Rand index scores state assignments independently of the choice of integer IDs.

.. code-block:: pycon

   >>> abc = np.repeat([0, 1, 2], 40)
   >>> np.array_equal(extract_cps(abc), true_cps)
   True
   >>> ari.compute(labels, abc)["score"] < 1.0
   True

How soon can we raise an alarm?
-------------------------------

An online detector processes points as they arrive. Each event records the
estimated change ``position`` and the ``detection_time`` when the detector
emitted the alarm. Both are zero-based sample indices. For this short example,
FOCuS calibrates on the first 20 points and processes the series in two chunks.
:doc:`FOCuS detector <../detectors/focus>`

.. code-block:: pycon

   >>> from tsseg.algorithms import FOCuSDetector
   >>> detector = FOCuSDetector(threshold=50.0, n_calibration=20)
   >>> first = detector.update(X[:60])
   >>> first[["position", "detection_time"]].tolist()
   [(40, 41)]
   >>> second = detector.update(X[60:])
   >>> second[["position", "detection_time"]].tolist()
   [(80, 81)]

Consider two hand-built event logs for the same recording. One locates each
change exactly and raises the alarm 15 points later. The other estimates each
position two points late and emits an alarm three points after the true change.
With a localization margin of one point, the first log wins. With a deadline
of five points, the second log wins. ``OnlineF1Score`` matches the first alarm
at or after each true change, strictly before its deadline and the next change.

.. code-block:: pycon

   >>> from tsseg.algorithms.base_online import make_events
   >>> from tsseg.metrics import F1Score, OnlineF1Score
   >>> precise_late = make_events([40, 80], [55, 95])
   >>> near_prompt = make_events([42, 82], [43, 83])
   >>> logs = (precise_late, near_prompt)
   >>> boundary_f1 = F1Score(margin=1)
   >>> [boundary_f1.compute(true_cps, log["position"], n_timepoints=len(X))["score"]
   ...  for log in logs]
   [1.0, 0.0]
   >>> alarm_f1 = OnlineF1Score(max_delay=5)
   >>> [alarm_f1.compute(true_cps, log, n_timepoints=len(X))["score"] for log in logs]
   [0.0, 1.0]

For a streamed recording, pass ``detector.events_`` and
``n_timepoints=detector.n_seen_`` to ``OnlineF1Score``. The metric also reports
delay, localization error and a false-alarm rate. :doc:`Evaluation <../evaluation>`

Related toolkits
----------------

* ruptures focuses on offline change point detection with a choice of search
  methods and segment costs. tsseg adapts several of those methods.
  `ruptures project <https://github.com/deepcharles/ruptures>`_
* Skchange provides changepoint and segment-anomaly estimators with
  configurable scorers. `Skchange detector reference
  <https://skchange.readthedocs.io/en/stable/user_guide/detectors/index.html>`_
* aeon includes segmentation in its time series learning toolkit. tsseg
  follows its batch segmenter conventions, including the boundary and
  per-point output formats. `aeon segmenter API
  <https://www.aeon-toolkit.org/en/latest/api_reference/auto_generated/aeon.segmentation.base.BaseSegmenter.html>`_

For guidance on a first method, see :doc:`../detectors/choosing`.

tsseg brings offline boundary detection, recurring-state labelling and
streaming alarm logs together with metrics for each output. The
:doc:`taxonomy <../taxonomy>` and :doc:`detector reference <../detectors/index>`
describe which output, guidance and optional dependencies each method supports.
