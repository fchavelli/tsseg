# FOCuS, MD-FOCuS and NP-FOCuS

Functional Online CuSUM: online detection of a change in the mean of a
Gaussian stream, with the exact likelihood ratio statistic computed at a
cost of about `log(n)` per point by functional pruning (`FOCuSDetector`;
on several channels, MD-FOCuS), and its non-parametric version for a change
in distribution (`NPFOCuSDetector`).

## Key properties

- Type: change point detection, online (`update` API)
- Unsupervised (detection threshold, no number of change points)
- `FOCuSDetector`: univariate or multivariate (MD-FOCuS, a change at the
  same time in the mean of every channel); Gaussian noise of known standard
  deviation (`sigma`)
- `NPFOCuSDetector`: univariate, independent points, any change in
  distribution; quantiles from a probation period of each segment
- Unknown pre- and post-change means (Section 3 of the paper)
- Restarts at each detected change, replaying the points after it

## Algorithm overview

For the `n` points since the last restart, with cumulative sums `S_t`, the
statistic is the maximum over the change time `tau` of
`S_tau**2 / tau + (S_n - S_tau)**2 / (n - tau) - S_n**2 / n`, the
likelihood ratio of a change at `tau` against no change. Only the change
times on the convex hull of the points `(t, S_t)` can maximise it, now or
later: FOCuS keeps them, for increases and for decreases, and drops the
others as each point arrives. A change is detected when the statistic
exceeds the threshold; the detector then restarts at the estimated change and
replays the points after it.

On `p` channels (MD-FOCuS) the statistic is the sum of the channel
statistics for a common change time, and the candidates kept are the
vertices of the convex hull of the points `(t, S_t)` in dimension `p + 1`,
recomputed with QuickHull when the candidate set has doubled. Above 3 channels
every change time is evaluated instead, which is faster and gives the same
statistic. NP-FOCuS runs
a Bernoulli FOCuS on the indicators `y_t <= q_m` for each quantile `q_m` and
detects a change when the sum or the maximum of their statistics exceeds its
threshold.

## Origin

- Paper: G. Romano, I. A. Eckley, P. Fearnhead and G. Rigaill, *Fast Online
  Changepoint Detection via Functional Pruning CUSUM Statistics*, JMLR
  24(81):1-36, 2023, [arXiv:2110.08205](https://arxiv.org/abs/2110.08205).
- Package: G. Romano, K. Ward, Y. Fan, G. Rigaill, V. Runge, I. A. Eckley and
  P. Fearnhead, *focus and focus-cpt: Fast Online Changepoint Detection in R
  and Python*, [arXiv:2607.19961](https://arxiv.org/abs/2607.19961), 2026.
- MD-FOCuS: L. Pishchagina, G. Romano, P. Fearnhead, V. Runge and
  G. Rigaill, *Online Multivariate Changepoint Detection: Leveraging Links
  With Computational Geometry*, JRSS-B 88(1):171-194, 2026,
  [doi:10.1093/jrsssb/qkaf046](https://doi.org/10.1093/jrsssb/qkaf046),
  [arXiv:2311.01174](https://arxiv.org/abs/2311.01174).
- NP-FOCuS: G. Romano, I. A. Eckley and P. Fearnhead, *A Log-Linear
  Nonparametric Online Changepoint Detection Algorithm Based on Functional
  Pruning*, IEEE Transactions on Signal Processing 72:594-606, 2024,
  [doi:10.1109/TSP.2023.3343550](https://doi.org/10.1109/TSP.2023.3343550),
  [arXiv:2302.02718](https://arxiv.org/abs/2302.02718).
- Source: [gtromano/unified_focus](https://github.com/gtromano/unified_focus),
  commit `f65f781` (focus-cpt 0.1.11). `detector.py` adapts its univariate
  Gaussian core: the candidate pruning of `include/Info.h`
  (`OneSideUnivariateInfo`, `UnivariateInfo`) and the Gaussian statistic of
  `include/Costs.h` (`compute_costs_gaussian_helper`, without `theta0`); each
  run subtracts its first point before summing (same statistic, accurate far
  from zero). `detector.py` also adapts the multivariate core
  (`include/MultivariateInfo.h`: hull pruning, circular projections; the
  pruning schedule follows Algorithm 1 of the paper, alpha 2 and beta 1) and `nonparametric.py` the
  non-parametric one (`include/NonparametricInfo.h`,
  `include/CostsNonparametric.h`, `compute_costs_bernoulli_helper` of
  `include/Costs.h`). The restart after a detection follows the paper's application
  (Section 5).
- License: focus-cpt is GPL-3.0-or-later; the adapted code keeps that license
  (see `LICENSE`), the rest of the directory is AGPL-3.0-only, like tsseg.

## Not included

FOCuS0 (known pre-change mean), R-FOCuS (biweight loss), the threshold
inflation of the paper's application, the sparse and thresholded statistics
and the known pre-change mean variant of MD-FOCuS, and the package's other
models (Poisson, Bernoulli, Gamma, autoregressive).

## Citation

```bibtex
@article{romano2023fast,
  title   = {Fast Online Changepoint Detection via Functional Pruning {CUSUM} Statistics},
  author  = {Romano, Gaetano and Eckley, Idris A. and Fearnhead, Paul and Rigaill, Guillem},
  journal = {Journal of Machine Learning Research},
  volume  = {24},
  number  = {81},
  pages   = {1--36},
  year    = {2023},
  url     = {https://jmlr.org/papers/v24/21-1230.html}
}

@article{pishchagina2026online,
  title   = {Online Multivariate Changepoint Detection: Leveraging Links With Computational Geometry},
  author  = {Pishchagina, Liudmila and Romano, Gaetano and Fearnhead, Paul and Runge, Vincent and Rigaill, Guillem},
  journal = {Journal of the Royal Statistical Society Series B: Statistical Methodology},
  volume  = {88},
  number  = {1},
  pages   = {171--194},
  year    = {2026},
  doi     = {10.1093/jrsssb/qkaf046}
}

@article{romano2024loglinear,
  title   = {A Log-Linear Nonparametric Online Changepoint Detection Algorithm Based on Functional Pruning},
  author  = {Romano, Gaetano and Eckley, Idris A. and Fearnhead, Paul},
  journal = {IEEE Transactions on Signal Processing},
  volume  = {72},
  pages   = {594--606},
  year    = {2024},
  doi     = {10.1109/TSP.2023.3343550}
}
```
