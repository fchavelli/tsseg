Plan detector time and memory
=============================

Budget for each detector instance and each concurrent fit. Use the number of
time points *n* and channels *d* after choosing the time axis. A float64
array of that shape alone uses :math:`8nd` bytes. Peak process memory also
includes imports, the caller's array, any converted or retained input,
temporary workspaces and the result. After a fit, arrays owned by a retained
estimator can continue to occupy memory.

Offline fits
------------

* **Bottom-up kernels.** With ``backend="python"``, RBF and cosine both
  retain a float64 Gram matrix of :math:`8n^2` bytes. At Gram construction,
  RBF holds distances, scaled distances and exponential output together
  (:math:`24n^2` bytes). For cosine the dot products, denominators, output
  and Boolean mask take :math:`25n^2` bytes. Fitting retains an owned
  float64 copy of the input. ``backend="numba"`` avoids a dense Gram
  and still does pairwise work. ``backend="auto"`` selects Numba when it is
  installed. If RBF infers ``gamma`` in an environment without Numba, its
  median-distance initialization also creates a condensed distance array.
  See :doc:`../detectors/bottomup`.
* **E-Agglo.** With *m* initial blocks, the distance and merge-history arrays
  together retain :math:`40m^2 + 8m` bytes, alongside an input snapshot.
  The singleton default makes :math:`m=n`. An explicit ``member`` groups
  initial blocks and restricts eligible boundaries. Distance initialization
  still compares all observations, with :math:`O(n^2d)` work.
  See :doc:`../detectors/eagglo`.
* **Laplacian.** For an effective window length
  :math:`w=\min(\mathtt{window\_size},\max(8,\lfloor n/4\rfloor))` and
  :math:`n\geq w`, the frame count is
  :math:`N=1+\lfloor(n-w)/\mathtt{step}\rfloor`. With a non-degenerate graph,
  a single float64 frame matrix uses :math:`8N^2` bytes. The recurrence,
  smoothed recurrence, path and Laplacian alone account for four such
  matrices during embedding. Gathering frames adds :math:`8Nwd` bytes
  for float64 input. More channels also enlarge frame features and distance
  computations. The dense eigensolve can grow cubically with *N*. A larger
  explicit ``step`` uses fewer frames and coarsens where boundaries can fall.
  See :doc:`../detectors/laplacian`.
* **HDP-HSMM.** Inference considers up to *D* segment durations on *T*
  modelled points, with roughly :math:`TK(D+K)` duration and transition
  work per Gibbs sweep for ``n_max_states=K``. With ``trunc=None``,
  :math:`D=T`. Full-covariance emissions also require :math:`O(d^2)`
  storage per state and :math:`O(Td^2+d^3)` Gaussian likelihood work per
  state and sweep. With the default ``max_len=2000``, longer inputs are
  aggregated into blocks of :math:`\lceil n/2000\rceil` points, and the
  labels are then expanded back to length *n*. Set ``max_len=None`` to
  fit at original resolution. The fit keeps a copy of the original input
  and *n* labels in either case. An explicit ``trunc`` caps the modelled
  segment duration, expressed in original sample units and rounded up to a
  whole block when aggregating. Choose the cap according to the durations
  the model needs to represent. See :doc:`../detectors/hdp_hsmm`.

Measured offline costs
~~~~~~~~~~~~~~~~~~~~~~

Each cell shows median elapsed seconds and median process peak MiB over
three runs. See :ref:`resource-measurement-protocol` for the setup.

.. list-table::
   :header-rows: 1

   * - Configuration
     - Time points
     - 2 channels (s / MiB)
     - 16 channels (s / MiB)
   * - Bottom-up RBF (Python)
     - 1,000
     - 0.0243 / 315
     - 0.0276 / 315
   * - Bottom-up RBF (Python)
     - 4,000
     - 0.263 / 659
     - 0.295 / 660
   * - Bottom-up RBF (Python)
     - 8,000
     - 1.84 / 1,758
     - 1.93 / 1,759
   * - Bottom-up RBF (Numba)
     - 1,000
     - 0.213 / 330
     - 0.223 / 330
   * - Bottom-up RBF (Numba)
     - 4,000
     - 0.396 / 331
     - 0.616 / 331
   * - Bottom-up RBF (Numba)
     - 8,000
     - 1.06 / 332
     - 2.2 / 334
   * - Bottom-up cosine (Python)
     - 1,000
     - 0.0206 / 317
     - 0.0235 / 317
   * - Bottom-up cosine (Python)
     - 4,000
     - 0.21 / 675
     - 0.221 / 676
   * - Bottom-up cosine (Python)
     - 8,000
     - 2.23 / 1,819
     - 2.14 / 1,823
   * - E-Agglo (singletons)
     - 512
     - 0.23 / 339
     - 0.231 / 340
   * - E-Agglo (singletons)
     - 2,048
     - 0.713 / 489
     - 0.794 / 490
   * - E-Agglo (singletons)
     - 4,096
     - 2.38 / 963
     - 2.55 / 965
   * - Laplacian (guided)
     - 4,096
     - 0.0335 / 300
     - 0.0526 / 309
   * - Laplacian (guided)
     - 16,384
     - 0.202 / 351
     - 0.252 / 383
   * - Laplacian (guided)
     - 49,152
     - 3.17 / 766
     - 3.54 / 854
   * - HDP-HSMM (original resolution)
     - 512
     - 0.249 / 331
     - 0.242 / 331
   * - HDP-HSMM (original resolution)
     - 2,048
     - 0.82 / 332
     - 0.807 / 333
   * - HDP-HSMM (original resolution)
     - 4,096
     - 2.49 / 333
     - 2.63 / 336

At 4,096 points and 16 channels, supplying 16-point initial blocks to
E-Agglo reduced the two retained quadratic arrays from 640 MiB to 2.5 MiB.
The fit took 1.79 s and peaked at 333 MiB.

For HDP-HSMM at the same shape, a ``trunc=256`` run took 0.51 s with a
336 MiB peak. Using ``max_len=2000`` with ``trunc=None`` took 0.49 s
with a 333 MiB peak and modelled 1,366 points in three-point blocks.
Both fits retained a 512 KiB snapshot of the input plus 32 KiB of labels.
These examples use five sweeps and up to six states. The defaults are 20
sweeps and up to 20 states.

For 49,152 points and 16 channels, unguided Laplacian (``n_states=None``)
took 7.68 s with an 855 MiB peak. It used the same 3,065 frames as the
guided run in the table and estimated the state count on those features.

Streaming histories and event logs
----------------------------------

The ``online:memory`` tag describes stream state and excludes ``events_``.
Each event record takes 24 bytes for ``position``, ``detection_time`` and
``score``. An append temporarily holds the old and new arrays. Include
buffers for the input chunk, any caller-owned event copies, and previous
state kept by the caller. Budget a long-running stream using the expected
event count over its intended horizon.

**BOCPDMS** retains live sufficient statistics for pruned run lengths and
one MAP value per observed point plus its initial value. The MAP buffer
starts at 1,024 float64 slots and doubles when full. The current run-length
and model posteriors are computed from the live filter. Saving snapshots at
every point would add a caller-owned posterior history. The largest
live arrays for a model of lag *L* are the Gram statistics and regression
moments. AR has *d* Gram matrices per run with :math:`k=L+1` regressors.
VAR shares one Gram matrix across channels with :math:`k=Ld+1`. The float64
payload for *R* retained runs is :math:`8R(gk^2+dk+3)` bytes, where
:math:`g=d` for AR and :math:`g=1` for VAR, including three scalar arrays
per run. Sum this over the selected models. Count the lag window and
temporary solve buffers as additional memory. See :doc:`../detectors/bocpdms`.

**NEWMA** keeps bounded model state after warm-up. A busy stream can
continue growing its event log. **Bagel** also keeps weights for old
candidates within a segment, even with a fixed particle budget.
**Online BOCD** can grow its current run-length posterior until a restart,
especially with pruning disabled. See :doc:`../detectors/newma`,
:doc:`../detectors/bagel`, :doc:`../detectors/bocd_online`.

Measured streaming costs
~~~~~~~~~~~~~~~~~~~~~~~~

The same units apply. All calls used chunks of 128 points, with the full
source array live in the caller during measurement.

.. list-table::
   :header-rows: 1

   * - Configuration
     - Time points
     - 2 channels (s / MiB)
     - 16 channels (s / MiB)
   * - BOCPDMS (AR)
     - 256
     - 0.161 / 293
     - 0.314 / 294
   * - BOCPDMS (AR)
     - 2,048
     - 1.32 / 293
     - 2.72 / 294
   * - BOCPDMS (AR)
     - 4,096
     - 2.59 / 293
     - 5.65 / 294
   * - BOCPDMS (VAR)
     - 256
     - 0.172 / 294
     - 0.914 / 300
   * - BOCPDMS (VAR)
     - 2,048
     - 1.41 / 294
     - 7.65 / 300
   * - BOCPDMS (VAR)
     - 4,096
     - 2.65 / 294
     - 15.2 / 300
   * - NEWMA (alternating levels)
     - 8,192
     - 0.0957 / 294
     - 0.112 / 296
   * - NEWMA (alternating levels)
     - 65,536
     - 0.465 / 296
     - 0.587 / 302

At 16 channels BOCPDMS retained 241 KiB of live AR run statistics or
2.05 MiB for VAR. Both modes allocated 8, 32 and 64 KiB of MAP history
at 256, 2,048 and 4,096 points, respectively. NEWMA on the 65,536-point,
16-channel stress stream retained 1,023–1,024 events (about 24 KiB).
The quiet control took 0.43 s with a 302 MiB peak and emitted zero events.

Proposed preflight checks
-------------------------

An advisory check could take a per-worker memory or time budget, then show
the values driving the estimate before the fit or stream replay starts.
Report the chosen backend, dtype, shape and configuration. Use allocation
sizes to estimate required memory and a comparable measured run to
account for runtime overhead and temporary allocations.

* A **512 MiB process budget** calls for an alert on the measured Python
  RBF configuration at 4,000 points and 16 channels (659.6–659.8 MiB).
  Its three working matrices account for about 366 MiB, so the array
  estimate alone would miss this crossing. At 1,000 points it peaked at
  about 315 MiB.
* The same budget calls for an alert on **Laplacian** at 16,384 points and
  16 channels with ``step=8`` (2,033 frames, median 1.21 s, 559.4–559.6
  MiB). At ``step=16`` it used 1,017 frames and peaked at 383.2–383.5 MiB.
* A **10 s replay budget** calls for an alert on **BOCPDMS VAR** with 16
  channels at 4,096 points (14.35–15.59 s in the tested workload). At
  2,048 points the same configuration took 7.14–8.26 s.

For Laplacian, include the frame count and ``step``. For HDP-HSMM, report
the block factor and effective duration limit before inference. An
aggregation notice should give the original length and modelled length
even when the resulting run fits the budget. For streams, estimate the MAP
buffer from the intended horizon and the event log from an explicit event
budget or rate. Treat unmeasured configurations as such, and measure on the
deployment hardware before setting a time budget. A warning should leave
execution, input resolution and parameter choices to the caller.

.. _resource-measurement-protocol:

Measurement setup
-----------------

The runs use tsseg revision ``2c5b682`` on Linux x86-64 (Intel Core Ultra
7 165U), Python 3.12.12, NumPy 1.26.4, SciPy 1.15.3, scikit-learn 1.8.0
and Numba 0.61.2. One CPU and one numerical library thread were used per
fresh process. Timing begins at ``fit_predict`` or the first ``update``,
with Numba's disk cache primed. The Linux process peak RSS (VmHWM) includes
imports and the caller's input. A MiB is :math:`2^{20}` bytes.

For each of the seeds 17, 73 and 201, generate
``np.random.default_rng(seed).standard_normal((n, d))`` in float64. Multiply
the middle third ``X[n//3:2*n//3]`` by 1.5 and add 3 for the A-B-A input.
For the NEWMA stress run, use noise scaled by 0.2 around levels −4 and +4
that alternate every 64 points. Its quiet control uses the same scaled
noise centred at zero.

* Bottom-up uses two change points and ``cost_params={"gamma": 0.125}``
  for RBF. The Python and Numba backends are selected explicitly.
* E-Agglo starts with singleton blocks unless 16-point blocks are specified.
* Laplacian uses ``window_size=128``, spectral features, ``step=16``,
  ``n_states=3`` and ``random_state=seed``, except where noted.
* HDP-HSMM uses ``np.random.seed(seed)``, ``n_iter=5``,
  ``n_max_states=6``, ``max_len=None`` and ``trunc=None``, except where
  noted. It uses Numba for the duration messages.
* BOCPDMS uses the default lags 1–3 and run cap of 50 with the indicated
  model type.
* NEWMA uses ``window_size=20``, ``n_features=128``, ``bandwidth=1.0``,
  ``n_warmup=40``, ``threshold=0.3`` and ``random_state=seed`` to illustrate
  event storage on the synthetic stream.

Use the ranges at the example budget crossings to see how the resource
measurements varied over the three seeded workloads.
