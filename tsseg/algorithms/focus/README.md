# FOCuS

Functional Online CuSUM: online detection of a change in the mean of a
univariate Gaussian stream, with the exact likelihood ratio statistic
computed at a cost of about `log(n)` per point by functional pruning.

## Key properties

- Type: change point detection, online (`update` API)
- Unsupervised (detection threshold, no number of change points)
- Univariate; Gaussian noise of known standard deviation (`sigma`)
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

## Origin

- Paper: G. Romano, I. A. Eckley, P. Fearnhead and G. Rigaill, *Fast Online
  Changepoint Detection via Functional Pruning CUSUM Statistics*, JMLR
  24(81):1-36, 2023, [arXiv:2110.08205](https://arxiv.org/abs/2110.08205).
- Package: G. Romano, K. Ward, Y. Fan, G. Rigaill, V. Runge, I. A. Eckley and
  P. Fearnhead, *focus and focus-cpt: Fast Online Changepoint Detection in R
  and Python*, [arXiv:2607.19961](https://arxiv.org/abs/2607.19961), 2026.
- Source: [gtromano/unified_focus](https://github.com/gtromano/unified_focus),
  commit `f65f781` (focus-cpt 0.1.11). `detector.py` adapts its univariate
  Gaussian core: the candidate pruning of `include/Info.h`
  (`OneSideUnivariateInfo`, `UnivariateInfo`) and the Gaussian statistic of
  `include/Costs.h` (`compute_costs_gaussian_helper`, without `theta0`); each
  run subtracts its first point before summing (same statistic, accurate far
  from zero). The restart after a detection follows the paper's application
  (Section 5).
- License: focus-cpt is GPL-3.0-or-later; the adapted code keeps that license
  (see `LICENSE`), the rest of the directory is AGPL-3.0-only, like tsseg.

## Not included

FOCuS0 (known pre-change mean), R-FOCuS (biweight loss), the threshold
inflation of the paper's application, and the package's other models
(Poisson, Bernoulli, Gamma, non-parametric, autoregressive, multivariate).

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
```
