# Bagel

Bayesian online change point detection for linear Gaussian models: after each
point, the posterior probability that a change occurred, and of where, for a
change in mean or in level and slope, with a bounded number of posterior
particles obtained by merging neighbouring change candidates.

## Key properties

- Type: change point detection, online (`update` API)
- Unsupervised (detection threshold, no number of change points)
- Univariate; Gaussian noise of unknown (default) or known variance
- Models: change in mean (`model="mean"`), change in level and slope
  (`model="slope"`)
- Restarts at each detection, with the posterior of the post-change
  parameters as the prior of the next segment

## Algorithm overview

For the points of the current analysis, each candidate change time is a
particle: its weight (prior times marginal likelihood) and the conjugate
posterior of the parameters given a change there. Each new point adds a
candidate, updates every weight with the predictive density and every
posterior by a Kalman-type step (Theorems 2.1 to 2.4 of the paper). When the
particles exceed the budget, the neighbouring pair that minimises the weight
of the older one times the total variation distance between their posteriors
of the post-change parameters is merged; the relative weights inside each
merged group are kept, so the posterior of the change location is recovered.
A change is detected when `-log w0` (`w0`: posterior probability of no
change) exceeds the threshold; its position is the posterior mode of the
location. The analysis restarts at the next point, with the exact posterior
of the post-change parameters given that location as its prior.

## Origin

- Paper: Z. Yang, P. Fearnhead and D. Grose, *Bagel: A Fast Bayesian Online
  Changepoint Detection Algorithm for Linear Models via Posterior Merging*,
  [arXiv:2611.03230](https://arxiv.org/abs/2611.03230) (v1, 2 November 2026).
- Source: [zoeyyang404/bagel-changepoint](https://github.com/zoeyyang404/bagel-changepoint),
  commit `352ed03` (bagel-changepoint and bagelR 1.8.2). `_core.py` is a
  NumPy port of the shared C++ core (`bagel.h`, `theorem_1.h` to
  `theorem_4.h`, `prune.h`, the predictive densities), vectorised over the
  particles; tests compare it with the authors' core (equal to rounding).
  The detector (`detector.py`) adds the warm-up, the model presets and the
  restart after a detection, following the paper's application (Section 4).
- License: bagel-changepoint is GPL-2.0-or-later; the adapted code keeps that
  license (see `LICENSE`), the rest of the directory is AGPL-3.0-only, like
  tsseg.

## Not included

The pruning strategies the paper compares with (LP-P, LP-M), a geometric
prior on the change location (`p < 1`, not implemented by the authors' core
either), the continuous change in slope and the seasonal models, user-defined
features and priors, and multivariate series.

## Citation

```bibtex
@misc{yang2026bagel,
  title         = {Bagel: A Fast {Bayesian} Online Changepoint Detection Algorithm for Linear Models via Posterior Merging},
  author        = {Yang, Ziyang and Fearnhead, Paul and Grose, Dan},
  year          = {2026},
  eprint        = {2611.03230},
  archivePrefix = {arXiv},
  primaryClass  = {stat.ME},
  url           = {https://arxiv.org/abs/2611.03230}
}
```

## Integration decisions and resource scope

The adapter retains the upstream candidate-relative slope coordinates for merge
distances (Q1), the independent change prior used by the restart wrapper (Q2),
and a particle budget that includes the no-change particle (Q3). A budget M
therefore retains at most M-1 change representatives. Common-origin merge
distances and dependent-prior paper simulations are separate variants.

Defaults (Q4) retain the documented Gaussian simulation calibration; threshold
4 is not universal 1% false-alarm control. Calibration depends on p0, model,
horizon, warm-up and restart policy. Other inputs require their own assessment.

For fixed model dimension, posterior updates cost O(M) per point. Retained
location-weight arrays can require O(n) copying on a merge, where n is the
current segment length, so the whole update is O(M+n) in the worst case and
cumulative bookkeeping can be quadratic over a long change-free segment.
Memory is O(M+n), excluding the base event log. Recomputing the restart prior
also scans the retained segment at a detection. Bounded particles alone do not
promise constant time or bounded total memory. Lazy historical-weight storage
is a deferred optimization requiring posterior/reference parity tests.
