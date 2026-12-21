# MOSUM

Detection of multiple changes in the mean of a univariate series with moving
sums (MOSUM): the difference of the means of the windows before and after
each point, scaled by a local variance estimate, is compared with an
asymptotic critical value; candidates from several bandwidths are merged
bottom-up or pruned by localised exhaustive searches.

## Key properties

- Type: change point detection, offline
- Unsupervised (significance level `alpha`, no number of change points)
- Univariate; changes in the mean, independent errors with a locally
  constant variance (the asymptotic critical value assumes them)
- Linear time per bandwidth pair; the default grid has `O(log n)` bandwidths

## Algorithm overview

For a bandwidth pair `(G_l, G_r)` the statistic at `k` is
`sqrt(G_l G_r / (G_l + G_r)) |mean(x[k+1 .. k+G_r]) - mean(x[k-G_l+1 .. k])|`
divided by the square root of a local variance estimate, extended to the
boundaries with CUSUM statistics. Change points are local maxima above the
critical value `C_{n,G}(alpha)` that are the largest within `eta * G_l`
points on the left and `eta * G_r` on the right (eta-criterion), or the
maxima of intervals of at least `epsilon * (G_l + G_r) / 2` consecutive
exceedances (epsilon-criterion; the package's rule, one point less than the
JSS paper's eq. 8).

- `procedure="local_prune"` (default): candidates of every pair of a
  Fibonacci-like grid (`bandwidths.default`, ratio at most `max_unbalance`),
  then, from the candidate with the smallest p-value, a search over the
  conflicting candidates of its local environment for the subset with the
  smallest Schwarz criterion `n/2 log(RSS/n) + m log(n)^1.01` among those the
  papers' rule examines (`m`: change points kept in the environment plus the
  candidates outside it).
- `procedure="bottom_up"`: candidates of symmetric bandwidths, from the
  smallest (given bandwidths are sorted), kept if at least `eta * G` from
  those already kept.
- `procedure="single"`: one bandwidth or one asymmetric pair.

## Origin

- Papers: B. Eichinger and C. Kirch, *A MOSUM procedure for the estimation of
  multiple random change points*, Bernoulli 24(1), 526-564, 2018,
  [doi:10.3150/16-BEJ887](https://doi.org/10.3150/16-BEJ887); H. Cho and
  C. Kirch, *Two-stage data segmentation permitting multiscale change
  points, heavy tails and dependence*, Annals of the Institute of
  Statistical Mathematics 74(4), 653-684, 2022,
  [doi:10.1007/s10463-021-00811-5](https://doi.org/10.1007/s10463-021-00811-5);
  A. Meier, C. Kirch and H. Cho, *mosum: A package for moving sums in
  change-point analysis*, Journal of Statistical Software 97(8), 1-42, 2021,
  [doi:10.18637/jss.v097.i08](https://doi.org/10.18637/jss.v097.i08).
- Source: R package [mosum 1.3.0](https://CRAN.R-project.org/package=mosum)
  (CRAN, 2026-12-09; source tarball SHA-256 `0b018e7b…dd17be`). `core.py`
  ports `mosum.stat`, `mosum`, `mosum.criticalValue`, `mosum.pValue`,
  `bandwidths.default`, `multiscale.grid`, `multiscale.bottomUp`,
  `multiscale.localPrune` (`local.prune`, `local.env`, `dup.merge`) and the
  C++ helpers `rolling_sum`, `eta_criterion_help`, `extract_sub` and
  `exhaust_sc`; the exhaustive search is vectorised over the combinations of
  one level, with the flags, visit order and strict comparisons of the C++
  code.
- tsseg rules: change points are the package's `cpts` (the last point of a
  segment counted from one is the first point of the next counted from
  zero); the series is centred first (shift-invariant statistic), so a
  constant series has no change point; mean differences and variances below
  the rounding error of the moving sums are zero, so a flat stretch has a
  zero variance; bandwidths of the default grid not
  smaller than `n / 2` are dropped (the package stops); a local cost that the
  package's exhaustive search left unevaluated (infinite) is computed when
  the package reads it; given bottom-up bandwidths are sorted.
- Package rules kept although the papers state them differently: the
  epsilon-criterion length; two candidates do not conflict when their
  distance is at least the larger of the facing bandwidths (`local.env`; the
  papers use their sum); exact ties of the exhaustive search go to the
  larger set (the papers take the smaller); after thinning more than 24
  conflicting candidates, the search uses the residual sum of squares
  before the merge.
- Checked against the JSS paper: the Nile example (`G = 20`,
  `alpha = 0.05`: change point 28, p-value 0.00308, jump 1.721) and the
  four `testData` examples (bottom-up and localised pruning on the same
  series, single asymmetric bandwidth, localised pruning on `blocks`) regenerated with R's random number
  generator give the printed change points and candidate sets
  (`tests/reproduction/test_mosum_jss.py`).
- License: mosum is GPL (>= 3) (see `LICENSE`); the rest of the directory is
  AGPL-3.0-only, like tsseg.

## Not included

Custom thresholds (`threshold.custom`, `threshold.function`), bootstrap
confidence intervals (`confint`), the multivariate procedures (`mosum.mv`,
`multiscale.localPrune.mv`), relative (fractional) bandwidths and the
variance estimates `custom` and `global`.

## Citation

```bibtex
@article{eichinger2018mosum,
  title   = {A {MOSUM} procedure for the estimation of multiple random change points},
  author  = {Eichinger, Birte and Kirch, Claudia},
  journal = {Bernoulli},
  volume  = {24},
  number  = {1},
  pages   = {526--564},
  year    = {2018},
  doi     = {10.3150/16-BEJ887}
}

@article{cho2022twostage,
  title   = {Two-stage data segmentation permitting multiscale change points, heavy tails and dependence},
  author  = {Cho, Haeran and Kirch, Claudia},
  journal = {Annals of the Institute of Statistical Mathematics},
  volume  = {74},
  number  = {4},
  pages   = {653--684},
  year    = {2022},
  doi     = {10.1007/s10463-021-00811-5}
}

@article{meier2021mosum,
  title   = {mosum: A Package for Moving Sums in Change-Point Analysis},
  author  = {Meier, Alexander and Kirch, Claudia and Cho, Haeran},
  journal = {Journal of Statistical Software},
  volume  = {97},
  number  = {8},
  pages   = {1--42},
  year    = {2021},
  doi     = {10.18637/jss.v097.i08}
}
```
