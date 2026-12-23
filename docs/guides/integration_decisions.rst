Integration decision register
=============================

Follow-ups to the 6 December 2026 audit, under :doc:`integration_policy`.
The responsible role for open entries is the detector maintainer; no individual
owner has been assigned. Entries are implementation dispositions and work to
verify, not claims of completed paper reproduction or independent approval.

Correctness and compatibility
-----------------------------

* **GridCP / E-Agglo / ClaSP / numeric inputs:** fixes from PRs 210, 208,
  203, 204 and 205 are merged in main through ``84ab008``. They preserve caller
  arrays/raw snapshots and float32 support. The audit follow-up retains those
  implementations unchanged; combined input regressions verify compatibility.
  Recompute results affected by historical incorrect axis handling.
* **ClaSP / CLaP constant channels (PR 215):** resolved software defects in
  distance-profile standardization and automatic window selection. Constant
  channels now contribute zero to neighbour distances and are excluded from
  window estimation unless all channels are constant. Recompute results on
  such inputs; this does not resolve the known mean-shift quality limitation
  of z-normalized subsequences.
* **Laplacian input handling (PR 242):** drop constant channels before standardisation
  and frame construction. Rounded standard deviations and extra coordinates
  in zero-feature placeholders previously changed graph weights and labels.
  Zero complete frames now take the existing single-state fallback, and
  infinite samples raise before frame construction. Standardisation overflow
  now raises instead of erasing variation. Recompute guided and
  inferred results for series with constant channels. The nearest-frame
  edge support and cosine affinity remain the accepted model choices.
* **E-Agglo selection (PR 216):** accepted departure from ``ecp``: exact ties
  in the objective select the later merge step, with fewer change points.
  A final single circular cluster has no boundary. Constant-series and
  circular-cluster regressions resolve the previous spurious boundaries;
  recompute results with tied maxima or a last-merge optimum. Other energy
  statistic and circular-adjacency conventions remain as documented.
* **UI parameter hints (PR 214):** resolved schema defect: single boolean
  types use ``HasType((bool,))``. Hint generation is checked for every
  registered detector; numerical validation and outputs are unchanged.
* **ChangeFinder:** use previous-model variance for predictive loss in both
  stages, with explicitly named legacy scoring for old results. Fixed thresholds
  require recalibration when switching. Per-stage models/losses and baseline
  calibration are separate extensions. Retain L2 projection, upward crossings
  and look-back localization as named adapter choices, not paper boundaries.
* **BEAST:** retain per-channel calls and support/median-count pooling. Pooling
  can miss asynchronous changes; union is a different mode. Seasonal calls now
  use process isolation by default, and failed posterior estimates raise explicit
  errors. Upstream native defects remain; isolation protects the caller without
  repairing the dependency. Do not run unsafe native probes in the parent process.
* **TICC / offline BOCD:** retain window-start/beta convention and conditional
  grid-constrained MAP respectively. Warn for explicitly changed inactive
  settings and plan removal in a breaking release; record affected old scores.
* **TICC empty-state reassignment:** the donor covariance and precision now
  transfer together. A stale precision could make the likelihood and
  composite BIC inconsistent with the Gaussian model used for assignment.
  The window-size 1 and 3 regressions in ``test_ticc_complete_windows.py``
  compare the fitted likelihood with an independent Gaussian calculation.
  Refit affected saved models and recompute BIC-selected results when an
  evaluated candidate stopped with a reassigned state.
* **SeededBinSeg:** PR 73 resolves scaling/augmentation/randomness questions.
  Retain raw-unit absolute penalties, cap and greedy defaults. Randomness tags
  now refresh after ``set_params`` before fitting. Cap/colored-noise scope
  remains relevant; do not reopen the fixed scaling blocker.
* **ClaSS / FLOSS:** PRs 167/184 resolve edge/split and profile-access concerns.
  Retain explicit score support/direction and distinguish short replay
  finalization from streaming readiness.
* **tGLAD solver:** the bundled uGLAD code excluded commercial use, so it is
  replaced by a solver written from the three papers. Constant penalties give
  scikit-learn's graphical lasso, training reaches the known minimum of the
  loss, and the update has an exact gradient at repeated eigenvalues
  (``test_tglad.py``). The scores follow those of the former solver without
  being equal to them: rerun benchmark cells. Correlation input, the
  eigenvalue floor and counting each pair once are named adapter choices. The
  univariate fallback is kept for compatibility but is not in the papers and
  over-segments stationary noise; refusing univariate series is a separate
  API decision.
* **TIRE / ESPRESSO / TSCP2:** numerical/time-unit/profile/threshold and learned-
  parameter fixes shipped in later PRs. Recompute affected benchmark cells;
  retain physical-unit and changed-data tests, without universal quality claims.

Accepted scope and evidence follow-ups
--------------------------------------

* **GaussianHMM (PR 240):** infinite observations and nonfinite path scores could
  silently produce labels. Finite input checks and likelihood and Viterbi
  regressions in ``test_gaussian_hmm.py`` cover this inference defect. Rerun
  affected fits and predictions at a representable scale. Retain the plain
  diagonal-emission HMM without durations. Flicker and
  cap saturation are suitability limits; sticky/duration models are extensions.
* **RuLSIF:** retain the upstream-equivalent estimator; freeze protocol,
  alignment, alpha and calibration before investigating the paper AUC gap.
* **ChangeForest:** guided best-first raw-gain selection is an adapter with
  best-effort counts. Dependence-aware significance/ranking is a new variant.
* **SST:** guidance is required. Document minimum length and blind score edges;
  an unsupervised selector is a separate decision, not an assumed fix.
* **Laplacian:** retain the named cosine/spectral-feature recipe and TSSEG count
  selector. Amplitude blindness is kernel-specific. Paper Euclidean/selector
  modes are extensions. `PR 246 <https://github.com/fchavelli/tsseg/pull/246>`_
  measured dense costs and proposed advisory preflight checks; the detector
  page keeps the effect of ``step``. A runtime warning policy remains an
  open interface decision.
* **TrendFiltering:** independent-channel slope-kink union is the supported
  target. A shared/group kink penalty is another model.
* **Cachalot:** candidate-conditional DP and independent-channel union are named
  choices. Preserve the precision reproduction gap and freeze its protocol.
* **SNLDS:** keep experimental scope pending representative seeds/data and
  TensorFlow numerical coverage. PR 134 closed unmerged; do not attribute its
  exploratory remedies to main. Track objective/default/RNG fixes separately.
* **Time2State / E2USD:** retain scale/mixed-window and global-RNG limitations;
  window resolution alone does not explain the learned-quality gap. Tail/channel
  fixes shipped. Compare the window-label oracle before relaxing quality tests.
* **ClaSP / CLaP:** unsupervised validation is a named choice, now exposed by
  both detectors: the significance test (claspy's default p-values) or a
  minimum score. Neither is better on every series; the test refuses more
  candidates as the series grows. The z-normalised distance stays the default;
  the Euclidean one sees level shifts but loses on shape changes.
* **HDP-HSMM:** the prior mean duration (``T / 3`` by default) is the setting
  that matters most and was reachable only through the absolute Poisson
  ``dur_beta``. ``n_change_points`` (guided) and ``dur_mean`` (fraction of the
  length) now set it; they are priors, not constraints. The default is kept:
  ``T / 3`` suits series with a few long segments and merges series with many
  short ones, and a shorter fixed value fails the other way.
* **Hidalgo:** intrinsic dimension need not separate equal-dimension mean/variance
  regimes. Preserve confidence-based ``-1`` labels and convergence diagnostics.
  PR 215 resolves a software defect distinct from that model limitation: the
  dimension sampler now bounds its rejection envelope on its proposal support
  ``[0, 200)``, preventing stalls when repeated rows push the posterior mode
  above 200. The target distribution retains that truncation; random draws can
  change in those cases. This does not establish convergence on every dataset.
  Revision ``0fdf1f6`` also resolves an incorrect conditional for empty
  manifolds with a Gamma shape below one: those draws now use the truncated
  Gamma inverse CDF instead of an exponential. Fixed-membership regressions
  compare prior-only dimension moments with analytical truncated-Gamma moments
  at two rates. Recompute affected subunit-prior fits; default-prior draws are
  unchanged.
  Prior lists are normalized to numeric vectors before posterior updates:
  Python list concatenation previously discarded the intended count/sufficient
  statistic updates. A list/array posterior-parity regression resolves this
  supported-input defect. Malformed and non-positive prior vectors now fail
  explicitly; recompute results obtained with list-valued ``a``, ``b`` or ``c``.

Online semantics and calibration
--------------------------------

* **BOCDOnline:** separated MAP-run-start acceptance and accepted-run posterior
  mass are the adapter, not constant-hazard reset mass. State Gaussian/channel
  assumptions, raw-unit priors and pruning limits; distinguish offline MAP.
* **Finite-horizon evidence:** `PR 248 <https://github.com/fchavelli/tsseg/pull/248>`_
  measured FOCuS, GridCP and NEWMA settings on held-out synthetic streams,
  including unmatched regimes and transfer to stress nulls. They hold for
  white noise only and are not published as settings; :ref:`online-threshold`
  keeps the procedure and the transfer failure. Calibration for deployment on
  recorded streams remains open.
* **FOCuS / MD-FOCuS:** known-noise Gaussian mean-shift target; distinguish exact
  and projected lower-bound hull modes. Projected pruning is not paper disjoint
  blocks. Dimension-aware thresholds and retained-history costs remain open.
* **NP-FOCuS:** relearned quantiles after restarts are an adapter. Record sum/max
  triggers, emitted sum score and strongest-quantile localization separately;
  fixed quantiles are another variant, not a universal calibration correction.
* **GridCP:** retain grid localization and defined zero-variance behavior after
  the ownership fix. Calibration is score/penalty/workload-specific; variance
  floors and shifted timestamps need a separate evaluated decision.
* **NEWMA:** retain formula-derived forgetting rates and excursion-start alarm
  positions. Resolve event-rate versus flagged-point calibration and scope
  random-feature/bandwidth/warm-up choices.
* **mSSA-CPD (PR 247):** evidence gap. The :ref:`mssa-mixed-evidence` freezes the
  generator, rank rule, noise estimate, cross-validation folds, base size and
  restart convention for a seeded experiment. Independent numerical checks
  agree on calibration, CUSUM and alarm times. Mean F1 on the five changed
  series is 0.361 / 0.333 for fixed / moving, versus 0.740 / 0.856 in Table 3.
  The fixed base also alarms on all five paired controls. Keep the detector
  experimental and interpret its positions as alarm times. The detector
  maintainer should revisit the reproduction: the authors' series are public
  (without licence) and confirm a gap, partly explained by a normalisation
  that the paper does not describe (:doc:`/detectors/mssa`). Settle the
  calibration protocol with the authors, and evaluate quality on held-out
  recorded data before changing defaults.
* **OCD:** Gaussian mean/diagonal assumptions remain. Document estimated-baseline
  and multi-change restart adaptations; measure run length/localization
  separately. Baseline modes and calibration persistence remain open.
* **Bagel (PRs 209/212):** retain upstream slope-coordinate merging (Q1), independent
  restart prior (Q2), and budget including the no-change particle (Q3) as named
  choices. Scope defaults to their calibration simulation (Q4), not universal
  1% control. PR 212 resolves the resource-documentation gap: historical-weight
  copying can take O(n) per merge and quadratic cumulative work over a segment;
  memory grows as O(M+n), excluding the event log. Lazy historical-weight
  storage is a deferred optimization requiring posterior/reference parity,
  not a prerequisite still awaiting the already completed merge.

Shared follow-ups
-----------------

**Linear segment costs (PR 241):** an empty least-squares residual summary could hide
a change when regressors were redundant. The explicit residual calculation
preserves the least-squares objective. The duplicate-intercept regression in
``test_linear_cost.py`` checks both PELT and DynP. Rerun affected linear
segmentations and derived scores. No other cost model changes.

**Ruptures wrapper cloning:** normalizing ``cost_params`` in the constructor
violated scikit-learn's clone contract for PELT, BinSeg, BottomUp, DynP and
Window. The constructors retain the supplied object and let the cost factory
resolve defaults at fit time. This integration fix is covered by direct and
nested-pipeline cloning, parameter updates, fitted serialization and parity
with the vendored solver. Callers can use an explicit dictionary or
``set_params`` to customize cost parameters.

**Fitted-state checks** now use the existing ``is_fitted`` flag for both
TSSEG's guard and scikit-learn's default ``check_is_fitted``. The hook fixes
false positives caused by constructor metadata and retained diagnostics.
It preserves that metadata, the ``fit_is_empty`` permission to predict or
update, and explicit scikit-learn attribute queries. The detector maintainer
owns this API contract. The common estimator checks and
``tests/test_fitted_state.py`` cover both axes, failed fits, retained fields,
cloning, pickle restoration, and calibrated and uncalibrated streams.
Existing fitted pickles keep their status and predictions.

Shared tests now fail on supported serialization failures and require an
intentional error for empty offline input. SNLDS/TS-CP2 fitted weights are
serialized explicitly, and TIRE reapplies its seed for deterministic replay.
Extend existing rank/dtype/ownership/causality/resume coverage. Keep
no-change, not-ready and failed inference distinct; evaluate ``position`` and
``detection_time`` separately. Resource metadata must identify excluded event
logs and histories. Discoverable contract metadata, dependency-specific numerical
CI, measured calibration and reproduction investigations remain open: this
register does not certify them complete. Each needs an assigned owner, fixed
protocol, evidence and resolving revision.
