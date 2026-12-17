.. _online-alarm-calibration:

Calibrate online alarms
=======================

Choose a maximum acceptable chance of at least one false alarm over a
specified number of monitored samples. Record the startup period separately.
For example, a 512-sample startup and a 1,024-sample horizon require 1,536
samples per replay. Use emitted events from ``update`` and count whether
any ``detection_time`` lies in the monitored interval. A fraction of
flagged points, an event count per hour and a probability per stream answer
different questions.

For a new workload, calibrate on representative no-change streams, keeping
the time dependence and channel scales of the intended input. Match the
startup length, feature processing and restart rules. Lock the setting before
confirmation on separate streams or recordings. Report alarm risk and its
uncertainty, and test missed changes and delay on the smallest or shortest
changes you need to detect. If you report mean time to first alarm, censor
quiet streams at the horizon and call the result a *restricted* mean.

Settings and evidence for synthetic streams
-------------------------------------------

The table gives candidates to replay for **one or three channels** at the
specified **post-startup horizon**. The inputs are time-first ``float64``.
IID calibration and confirmation use Gaussian noise with a common unit
standard deviation and independent channels. Separate FOCuS checks at scales
0.5, 1 and 2 agreed with the correct common ``sigma``. GridCP and NEWMA's
tested event times also agreed across those scales, with NEWMA estimating
the bandwidth from the prefix. Recalibrate for other dimensions, channel
weights or scales, startup lengths, noise models, or observation horizons.
The evidence here is held-out simulation. Deployment on recorded streams
requires separate confirmation.

* :doc:`FOCuS <../detectors/focus>` uses the Gaussian mean-change statistic
  in units of twice the log-likelihood ratio after dividing by the known
  common ``sigma``. Use ``projection_dim=None`` for the exact search and
  ``projection_dim=1`` for the tested three-channel projection. An alarm
  restarts the search at the estimated boundary and replays subsequent
  points already seen.
* :doc:`GridCP <../detectors/gridcp>` combines per-channel likelihood-ratio
  scores with ``aggregation="max"``. *Mean* uses ``score="gaussian_mean"``.
  *Mean or variance* uses ``score="gaussian_mean_or_variance"``. The floor
  applies to the centered score divided by the penalty. *Unit* sets
  ``enable_penalty=False`` and *growing* sets ``enable_penalty=True``.
  GridCP starts a new run at the sample after each alarm.
* :doc:`NEWMA <../detectors/newma>` uses ``window_size=64``,
  ``n_features=256``, ``n_warmup=512`` and the default adaptive threshold
  with bandwidth estimated from the prefix. The setting is the dimensionless
  ``threshold_coef``, a multiple of the running standard deviation of the
  squared feature discrepancy. The detector emits at the start of an
  above-threshold excursion and keeps updating its state. Its reported
  ``position`` is the alarm time.

For FOCuS and GridCP, use the table setting as ``threshold``, with
``n_calibration=512`` and ``threshold_factor=1.5``. The threshold is the larger
of that floor and 1.5 times the peak score over the initial samples. Both
methods suppress alarms during those samples and continue from the state
reached at their end. NEWMA replays the warm-up through its estimates and
excursion latch before monitoring begins.

Counts show how many of **500 streams** emitted at least one alarm. A
setting was eligible when 15–25 calibration streams alarmed (3–5%).
Eligible settings nearest 25 were selected, breaking ties toward the
smaller value. *Fine* marks settings selected from a finer, predefined grid
after the coarse grid yielded no match. The holdout reused the settings
without tuning them. IID parentheses give pointwise 95% Wilson intervals
for the per-stream probability. The other holdout columns use stationary
Gaussian AR(1) noise with coefficient 0.6 and unit-variance Student-t noise
with three degrees of freedom. These stress tests use the settings selected
on IID Gaussian data.

.. csv-table:: Candidate settings and alarm counts
   :header: "Detector", "Channels", "Monitored samples", "Setting", "Calibration IID", "Held-out IID (95% CI)", "AR(1)", "Student-t"
   :widths: 23, 7, 12, 12, 11, 17, 8, 10

   "FOCuS","1","1,024","20","15","18 (2.3–5.6%)","123","254"
   "FOCuS","1","4,096","24","16","15 (1.8–4.9%)","262","402"
   "FOCuS exact","3","1,024","28","16","5 (0.4–2.3%)","102","262"
   "FOCuS projected","3","1,024","28","16","5 (0.4–2.3%)","103","262"
   "GridCP mean, unit","1","1,024","18","15","15 (1.8–4.9%)","113","261"
   "GridCP mean, unit","1","4,096","20.75 (fine)","23","17 (2.1–5.4%)","249","422"
   "GridCP mean, unit","3","1,024","18.75 (fine)","21","24 (3.2–7.0%)","90","287"
   "GridCP mean, unit","3","4,096","22","24","26 (3.6–7.5%)","212","458"
   "GridCP mean or variance, unit","1","1,024","30","17","13 (1.5–4.4%)","92","263"
   "GridCP mean or variance, unit","1","4,096","32","25","23 (3.1–6.8%)","234","424"
   "GridCP mean or variance, unit","3","1,024","30","23","21 (2.8–6.3%)","76","292"
   "GridCP mean or variance, unit","3","4,096","36","20","18 (2.3–5.6%)","194","438"
   "GridCP mean, growing","1","4,096","0.5","21","20 (2.6–6.1%)","45","371"
   "NEWMA","1","1,024","6.3 (fine)","24","15 (1.8–4.9%)","4","11"
   "NEWMA","1","4,096","6.7 (fine)","23","26 (3.6–7.5%)","1","29"
   "NEWMA","3","1,024","5.6 (fine)","25","25 (3.4–7.3%)","3","21"
   "NEWMA","3","4,096","6.05 (fine)","21","17 (2.1–5.4%)","0","21"

Both three-channel FOCuS modes were unmatched at 4,096 samples. Floor 30
yielded 27 calibration alarms and floor 32 yielded 14 in each mode.
GridCP with the growing penalty matched only for the one-channel mean score
at 4,096 samples. For the other growing-penalty combinations, even the
lowest tested floors gave at most 13 alarms. Once the fitted prefix
threshold dominates, lowering the floor leaves the effective cutoff at
that fitted value. Use the confirmation interval to judge uncertainty.
Fresh risk estimates can fall outside the selection band.

Two sensitivity checks illustrate the limits of copying a setting.

* Exact FOCuS on three IID unit-Gaussian channels with startup disabled
  (``n_calibration=0``) alarmed in 305/500 streams at threshold 20 and
  5/500 at 30 within 1,000 samples. Threshold 30 alarmed in 52/500 streams
  over 10,000 samples. With the constructor's 300-sample prefix and floor
  20, 53/500 streams alarmed in 1,000 total samples, including startup.
  At fixed threshold 20 with ``sigma=1``, halving the actual
  scale yielded 0/500 alarms within 1,000 samples and doubling it yielded
  500/500. For a persistent mean shift of 0.5 standard deviations per channel
  at sample 500, the increase from 20 to 30 reduced the count detected within
  64 samples from 487 to 475 and increased median decision delay from 18
  to 32 samples.
* NEWMA with coefficient 1.64, three channels, 512 startup samples and
  1,024 monitored samples flagged 7.47% of ready IID points, and every
  stream emitted an alarm. On the zero-stream control,
  every ready point was flagged and zero alarms were emitted. The excursion
  latch was set during the prefix. For a fixed deployment seed, confirm
  with that seed. The table averages over random feature draws as well as
  stream draws.

Detection, misses and timing
----------------------------

Consider the table's three-channel, 1,024-sample settings on streams with
two changes. From the first to the second change, the middle third either
shifts the mean by two noise standard deviations in each channel or doubles
the noise standard deviation. Each onset and return column counts on-time
alarms out of 500 true changes of that kind. Match the first alarm from the
true change up to, but excluding, the earliest of the next change, the
stream end and 64 samples after the change. Delay is ``detection_time``
minus the true index. Localization error uses ``position`` minus the true
index in absolute value. The table reports medians among the matched alarms.
Block delivery can add a wait until the end of the block. Extra alarms
include early, late and repeated events with no match.

.. csv-table:: Held-out detection on three-channel streams
   :header: "Middle regime", "Detector", "Onsets", "Returns", "Median delay (samples)", "Median error (samples)", "Extra alarms"
   :widths: 15, 25, 8, 8, 16, 16, 12

   "Mean shift","FOCuS exact","500","500","2","0","22"
   "Mean shift","GridCP mean, unit","499","500","3","0","38"
   "Mean shift","GridCP mean or variance, unit","500","500","6","0","21"
   "Mean shift","NEWMA","500","0","5","5","48"
   "Spread doubles","FOCuS exact","493","159","7","4","23,751"
   "Spread doubles","GridCP mean, unit","461","0","13","9","49"
   "Spread doubles","GridCP mean or variance, unit","499","429","26","4","86"
   "Spread doubles","NEWMA","397","0","14","14","303"

Where scale is known, exact FOCuS is a candidate for mean shifts across
channels. At floor 28, a weaker 0.5-standard-deviation shift was detected
on time at 474/500 onsets in exact mode and 473/500 in projected mode,
with 32 samples median delay across matches in each mode. Many extra alarms
when scale doubled show the risk of using the mean statistic for spread
changes. GridCP with the mean-or-variance
score found 85.8% of the spread returns in time (95% Wilson interval
82.5–88.6%). NEWMA was more conservative on the tested stress nulls, with
poor return detection for the tested level and spread shifts. In the
64-sample level regime, NEWMA again detected all onsets (99.2–100%) and no
returns (0–0.8%). Compare delay among hits alongside the miss count.

Where the values come from
--------------------------

* FOCuS takes its package floor of 20 from the upstream univariate example.
  On the likelihood-ratio scale used here the threshold is twice the
  univariate paper's value for the same comparison. The TSSEG constructor
  uses a 300-sample prefix and a multiplier of 1.5. The three-channel
  projection uses circular one-channel hulls to screen split candidates for
  the full score. The MD-FOCuS paper's disjoint-block approximation uses a
  different candidate search. See :doc:`the FOCuS references <../detectors/focus>`.
* GridCP's 2.8 comes from the upstream well-log example, calibrated by
  bootstrap for the mean score and growing penalty. The TSSEG constructor
  applies that floor with a 300-sample prefix and the 1.5 multiplier.
  Use the score and penalty of the specific experiment when reading a
  reported threshold. `GridCP paper, Section 3.2
  <https://arxiv.org/html/2608.18695v1#S3.SS2>`_.
* NEWMA uses the paper's pointwise heuristic coefficient of 1.64, with
  TSSEG's own warm-up replay and excursion-start event rule. The constructor
  uses window 250 and derives 500 warm-up samples and 2,670 random features.
  The table's smaller window, feature count and larger coefficients
  belong to the finite-horizon experiment. `NEWMA paper, Section 5.3
  <https://arxiv.org/html/1805.08061v4#S5.SS3>`_.

Replay a tested configuration
-----------------------------

This example feeds a three-channel mean shift and return to the three
detectors. The tuples contain ``(position, detection_time)`` in zero-based
samples.

.. code-block:: pycon

   >>> import numpy as np
   >>> from tsseg.algorithms import FOCuSDetector, GridCPDetector, NEWMADetector
   >>> seed, startup, horizon = 40_023, 512, 1_024
   >>> x = np.random.default_rng(seed).standard_normal((startup + horizon, 3))
   >>> x[startup + horizon // 3 : startup + 2 * horizon // 3] += 2.0
   >>> focus = FOCuSDetector(threshold=28, n_calibration=startup, threshold_factor=1.5,
   ...                       sigma=1.0, projection_dim=None)
   >>> grid = GridCPDetector(score="gaussian_mean", threshold=18.75, enable_penalty=False,
   ...                       n_calibration=startup, threshold_factor=1.5)
   >>> newma = NEWMADetector(window_size=64, n_features=256, n_warmup=startup,
   ...                       threshold_coef=5.6, random_state=seed + 1_000_000)
   >>> for detector in (focus, grid, newma):
   ...     events = detector.update(x)
   ...     print(events[["position", "detection_time"]].tolist())
   [(854, 854), (1194, 1196)]
   [(854, 856), (1195, 1197)]
   [(860, 860)]

To replay IID risk, omit the change and start a fresh detector for each
stream. The study drew three columns per stream with NumPy 1.26.4's
``default_rng`` (PCG64), retaining the first column when testing a single
channel. Calibration used seeds 20,000–20,499 and confirmation used seeds
40,000–40,499. NEWMA used the stream seed plus 1,000,000 for the random
features. The AR(1) simulation starts from a standard normal value and
scales subsequent Gaussian innovations to preserve unit variance. The
Student-t simulation divides draws with three degrees of freedom by
:math:`\sqrt{3}`. The results are pinned to two tsseg revisions.
`FOCuS revision <https://github.com/fchavelli/tsseg/commit/2e2ca7888b06d22db4d9c2a8cad1035c16167257>`_,
`GridCP and NEWMA revision <https://github.com/fchavelli/tsseg/commit/59665682398df249e59a391d94b858370e3cbb79>`_.

The candidate grids below reproduce the selection step. Combine the fine
grid with the coarse values when the coarse search is unmatched.

* FOCuS floors used ``16, 20, 24, 28, 30, 32, 36, 40, 48, 64``.
* GridCP with the growing penalty used ``0.5, 1, 1.5, 2, 2.8, 3.5, 5, 7, 10``,
  with fine steps of 0.025 from 0.025 to 10.
* GridCP with the unit penalty used
  ``8, 10, 12, 14, 16, 18, 20, 22, 24, 25, 26, 28, 30, 32, 36, 40, 48, 64``,
  with fine steps of 0.25 from 0.25 to 64.
* NEWMA used ``1.64, 2.5, 3, 4, 5, 6, 8, 12, 16``, with fine steps of 0.05
  from 0.05 to 16.

For comparisons with prior runs, keep their saved estimator parameters,
version and seed. Use ``n_calibration=0`` with the original floor for
FOCuS or GridCP runs that used a fixed threshold from stream entry.
If you adopt a different setting, rerun the affected detector's no-change,
alarm count, delay and localization evaluations. Record the new score,
penalty or projection where applicable and the window, prefix, scaling
and random features used to produce the new event log.
