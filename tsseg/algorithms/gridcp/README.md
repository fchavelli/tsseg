# gridcp

Online change point detection that runs an offline two-sample test after
each new point, but only at a sparse dynamic geometric grid of split points,
so that the cost per point and the memory grow as `log(n)`.

## Key properties

- Type: change point detection, online (`update` API)
- Unsupervised (detection threshold, no number of change points)
- Univariate and multivariate (per-channel statistics, `max` or `sum`)
- Gaussian likelihood ratio scores: change in mean (unknown or unit
  variance), in variance (zero mean), in mean and/or variance
- Full reset at each alarm (the paper's choice, Sections 3.2 and 7)

## Algorithm overview

After `t` points since the last reset, the grid holds `O(log t)` split
points whose lags `t - n1` are spaced geometrically (dense near the
present); the running sums of `x` and `x**2` before each split are kept and
recycled from one point to the next (Section 2.3 of the paper). At each
split the score is twice the log likelihood ratio of a change there, per
channel, combined over the channels, centred by its chi-squared mean and
divided by the penalty `log(tM) + sqrt(df log(tM))` (equation (5)). An alarm
is raised when the largest score over the grid exceeds the threshold
(equation (4)); the event position is the split of maximum score, and the
detector restarts from scratch at the next point.

## Origin

- Paper: P. A. J. Moen, S. G. Nielsen, E. B. Urheim, M. Tveten and
  I. K. Glad, *gridcp: Fast Online Changepoint Detection in Python*,
  [arXiv:2608.18695](https://arxiv.org/abs/2608.18695), 2026; the grid is
  defined in P. A. J. Moen, *A Grid-Based Methodology for Fast Online
  Changepoint Detection*, [arXiv:2504.09573](https://arxiv.org/abs/2504.09573),
  2026.
- Source: [peraugustmoen/gridcp](https://github.com/peraugustmoen/gridcp),
  commit `3c9fd00` (gridcp 0.1.0). `detector.py` ports, in NumPy without
  Numba, the grid update (`gridcp/detector.py`, `_update_grid`), the
  detector update and alarm rule (`GridDetector.update`), the penalty and
  aggregations (`gridcp/scores/_aggregation.py`) and the scores `CUSUM`,
  `GaussianMean` (diagonal covariance), `GaussianVariance` and
  `GaussianMeanOrVariance` (`gridcp/scores/`). Unlike gridcp, the
  shift-invariant scores sum each run after subtracting its first point
  (same statistics, accurate far from zero).
- License: gridcp is MIT (see `LICENSE`); the rest of the directory is
  AGPL-3.0-only, like tsseg.

## Not included

The full-covariance scores (`GaussianMean(cov_estimate="full")`,
`GaussianMeanOrCovariance`), the regression scores (`RegressionWald`,
`RegressionMcScan`), `ExponentialFamilyGLR`, `NPFOCuS`, the `max-sum` and
per-channel aggregations, and the Monte Carlo threshold calibration.

## Citation

```bibtex
@misc{moen2026gridcp,
  title         = {gridcp: Fast Online Changepoint Detection in {Python}},
  author        = {Moen, Per August J. and Nielsen, Sebastian G. and Urheim, Espen B. and Tveten, Martin and Glad, Ingrid K.},
  year          = {2026},
  eprint        = {2608.18695},
  archivePrefix = {arXiv},
  primaryClass  = {stat.ME}
}
```
