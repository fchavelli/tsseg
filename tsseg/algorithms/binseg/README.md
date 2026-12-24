# BinSeg (Binary Segmentation)

One of the oldest and most widely used change point detection algorithms.
Recursively applies a single-change test and splits the signal at the most
significant change point until a stopping criterion is met.

## Key properties

- Type: change point detection
- Semi-supervised (provide `n_cps`) or unsupervised (provide `penalty` or `epsilon`)
- Supports multiple cost models: L2, L1, RBF, linear, normal, cosine
- O(n log n) time in practice
- Univariate and multivariate

When `n_cps` is given, it takes precedence: any supplied `penalty` or `epsilon`
is ignored, with one `UserWarning` per ignored argument. Without `n_cps`,
provide at most one of `penalty` and `epsilon`; providing neither uses a penalty
of 10 on the scale of `pen_scale="bic"`.

## Implementation

Wraps the vendored ruptures `Binseg` solver.

- Origin: vendored from ruptures v1.1.8
- Costs `l1`, `l2`, `rbf`, `cosine`: with numba installed (`backend="auto"`),
  the best split of a segment is computed in numba (`ruptures/accel/`) from one
  sweep from each end, in O(n) (`l2`), O(n log n) (`l1`) or O(n^2) (kernels)
  instead of two cost evaluations per candidate, and the kernel costs without
  the n x n Gram matrix. It returns the same change points as the Python path
  (`backend="python"`).
- Ties: gains closer than 1e-9 of the segments' costs are tied; the last change
  point of a segment and the first segment win, as upstream among exact ties.
- Penalty: `pen_scale="bic"` makes `penalty` a coefficient on `log(n) * u`, u the
  cost of one sample of the whole signal (`ruptures.utils.bic_penalty`): d for
  `l2` on unit-variance channels, where it is the BIC penalty, 1 for the kernel
  costs. One value then applies across lengths, dimensions and costs.
- Licence: BSD 2-Clause (Copyright (c) 2017-2023, Charles Truong, Laurent Oudre, Nicolas Vayatis)

## Citation

```bibtex
@article{truong2020selective,
  title   = {Selective Review of Offline Change Point Detection Methods},
  author  = {Truong, Charles and Oudre, Laurent and Vayatis, Nicolas},
  journal = {Signal Processing},
  volume  = {167},
  pages   = {107299},
  year    = {2020}
}
```
