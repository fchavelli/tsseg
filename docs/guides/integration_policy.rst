.. _detector-integration-policy:

Detector integration acceptance
===============================

An integration promises a defined algorithm and API, not universal detection
quality. Reconcile original PR questions with current code and later fixes.
See :doc:`integration_decisions` for accepted variants and remaining work.

Classify and resolve concerns
-----------------------------

* **Model limitation:** state the target, assumptions and counterexample. A
  different model is an extension, not an assumed repair.
* **TSSEG adaptation:** name choices in selection, projection/fusion, alignment,
  initialization or restart; test the chosen semantics independently.
* **Software defect:** reproduce a violated contract, fix it and keep the
  regression. Dependency/native crashes are software defects, not model limits.
* **API ambiguity or pending decision:** choose core semantics before stable
  acceptance. Make unsupported/inactive settings discoverable.
* **Documentation or evidence gap:** correct the claim and record actual checks.
  A paper-reproduction gap alone does not establish a formula bug.

Keep API readiness separate from fidelity and empirical quality. **Stable**
requires the advertised contract and dependency-specific numerical checks.
**Experimental** permits explicitly scoped evidence/model-adapter uncertainty.
**Deferred** applies to unresolved core semantics or known supported-input
corruption. These are acceptance judgments, not a new registry status field.

Required contract and decision record
-------------------------------------

Record the target/model, source/paper revision, TSSEG departures, supported
types/dtypes/byte orders/ranks/axes, missing values, minimum length, multivariate
strategy, guidance and exact/best-effort/upper-bound count semantics. Specify
parameter precedence/no-ops, score units/direction/support, boundary versus alarm
and emission times, warm-up/finalization/restarts, randomness, dependencies and
worst-case costs including retained inputs, histories and event logs.

Every question needs an owner, accepted/resolved/deferred disposition, rationale,
alternatives, evidence, compatibility impact and resolving issue/PR/revision.
Crosslink old questions when PR updates are authorized. A PR-body review summary
is not an independent review or maintainer approval.

Verification and migration
--------------------------

Prove bugs with failing regressions and test overlapping fixes together on current
main. Exercise supported axes/ranks/dtypes, read-only/strided/reused caller arrays,
changed-data predictions, returned-array mutation, fitted serialization and
restored behavior. Supported failures must fail, not skip. Unsupported inputs
need intentional domain errors. Preserve streaming causality, chunk invariance,
reset and checkpoint/resume tests. Distinguish successful no-change, insufficient
data/not-ready and failed inference; never turn numerical failure into emptiness.

Label independent numerical oracles, upstream equivalence, actual published
experiments, approximate recreations, held-out quality and resource checks
separately. Shape tests certify none of the latter. Reproduction xfails need a
specific cause, owner and review trigger; never hide API failures in quality
xfails. Optional-dependency numerical coverage is required before stable promotion.

Separate paper, package, adapter and calibrated defaults. Calibration needs its
dimension, scale, null model, horizon, event/restart policy, seeds, repetitions
and uncertainty. Do not relax quality thresholds to conceal reproduction gaps.
Version result-affecting changes, provide explicit compatibility when appropriate,
identify stale overrides and benchmark cells to recompute. Correct numerical
fixes can lower measured quality; do not claim migration without rerunning it.
