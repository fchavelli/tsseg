# ocd

Online detection of a change in the mean of a high-dimensional Gaussian
stream, by likelihood ratio tests against simple alternatives of several
scales in each coordinate, aggregated across scales and coordinates.

## Key properties

- Type: change point detection, online (`update` API)
- Unsupervised (Monte Carlo thresholds for a target patience, no number of
  change points)
- Univariate and multivariate (designed for many channels; a univariate
  stream uses the diagonal statistic only)
- Change in mean, Gaussian observations with a diagonal covariance
- Constant memory and cost per point (`O(p^2 log p)` in the worst case)

## Algorithm overview

Each channel is standardised with a baseline mean and standard deviation
estimated on the first `n_baseline` points (by default 100 per channel, at
least 200). For each channel `j` and each alternative mean `b` of a signed
dyadic grid, a one-sided CUSUM tracks the best tail of the stream for testing
`N(b, 1)` against `N(0, 1)`. The *diagonal* statistic is the largest CUSUM;
the *off-diagonal* statistics sum, over the other channels, the squared
normalised sums of the same tail, with (sparse) or without (dense) a hard
threshold `2 log p`. A change is declared when one statistic exceeds its
Monte Carlo threshold (Section 4.1 of the paper: `1/e` quantiles of the peak
statistics over simulated streams of `patience` points). The event position
is the first point of the tail that fired; the detector then restarts with a
new baseline.

## Origin

- Paper: Y. Chen, T. Wang and R. J. Samworth, *High-dimensional, multiscale
  online changepoint detection*, Journal of the Royal Statistical Society:
  Series B 84(1), 234-266, 2022,
  [doi:10.1111/rssb.12447](https://doi.org/10.1111/rssb.12447)
  ([arXiv:2003.03668](https://arxiv.org/abs/2003.03668)).
- Source: R package [ocd 1.1](https://CRAN.R-project.org/package=ocd)
  (CRAN, 2020-10-07; source tarball SHA-256 `e220fc3c…60fe1a`).
  `detector.py` ports, in NumPy, `ocd_update` (tail lengths and tail sums
  stored once per distinct tail length, the three statistics) and `MC_ocd`
  (Monte Carlo thresholds) of `R/algorithms.R`, and the baseline estimation
  and declaration rule of `R/ocd.R` (`update_param`, `getData.OCD`,
  `checkChange`). The Monte Carlo streams are simulated in batches.
- tsseg rules (the package stops at its first declaration and reports no
  location): the baseline is estimated in the stream, on its first
  `n_baseline` points and again after each detection (with `n_baseline=0`,
  a known baseline, it stops at the first declaration, like the package); the
  event position is the start of the tail of the statistic that fired.
- License: ocd is GPL-3 (see `LICENSE`); the rest of the directory is
  AGPL-3.0-only, like tsseg.

## Not included

The variant `ocd'` (Algorithm 2), the theoretical thresholds (Theorems 1, 3
and 5) and the competing methods of the package (Mei, Xie and Siegmund,
Chan).

## Citation

```bibtex
@article{chen2022ocd,
  title   = {High-dimensional, multiscale online changepoint detection},
  author  = {Chen, Yudong and Wang, Tengyao and Samworth, Richard J.},
  journal = {Journal of the Royal Statistical Society: Series B (Statistical Methodology)},
  volume  = {84},
  number  = {1},
  pages   = {234--266},
  year    = {2022},
  doi     = {10.1111/rssb.12447}
}
```
