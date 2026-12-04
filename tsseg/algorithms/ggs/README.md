# GGS (Greedy Gaussian Segmentation)

Models each segment as a multivariate Gaussian distribution. Greedily selects
split points that maximise the total log-likelihood, then optionally refines
them with a local search.

## Key properties

- Type: change point detection
- Semi-supervised (`k_max`, an upper bound on change points)
- Multivariate (models full covariance structure)
- Greedy with optional refinement

## Usage

Use `k_max` to set the maximum number of change points. The search can return
fewer if another split does not improve the regularised likelihood;
`k_max=0` returns no change points. The default budget is 10.

```python
import numpy as np
from tsseg.algorithms import GreedyGaussianDetector

rng = np.random.default_rng(0)
X = np.concatenate(
    [
        rng.normal(0.0, 1.0, (150, 2)),
        rng.normal(3.0, 1.0, (100, 2)),
        rng.normal(-2.0, 0.5, (150, 2)),
    ]
)

# Up to two change points, returned as indices rather than state labels.
change_points = GreedyGaussianDetector(k_max=2, random_state=0).fit_predict(X)
```

## Implementation

Adapted from the aeon toolkit (`aeon.segmentation._ggs`), whose code is itself
adapted from the Stanford Convex Optimization Group's GGS repository.

- Origin: adapted from aeon, https://github.com/aeon-toolkit/aeon, itself
  adapted from https://github.com/cvxgrp/GGS
- Licence: BSD 3-Clause (aeon toolkit) and BSD 2-Clause (Copyright (c) 2018,
  Stanford University Convex Optimization Group)
- Licence file: `LICENSE` in this directory (both licences)

Difference from the reference code: in the split search
(`add_new_change_point`), the running mean of the left part starts from the
first sample, `data[0]`. The reference code (`ggs.py` of cvxgrp/GGS, kept in
aeon's `_ggs.py`) starts it from `data[0] / n`, `n` being the number of
channels, which is right only for a univariate series: every multivariate split
was scored with a wrong left covariance, and the change points depended on a
constant offset of the series. Univariate results are unchanged.

## Citation

```bibtex
@article{hallac2019greedy,
  title   = {Greedy Gaussian Segmentation of Multivariate Time Series},
  author  = {Hallac, David and Nystrup, Peter and Boyd, Stephen},
  journal = {Advances in Data Analysis and Classification},
  volume  = {13},
  pages   = {727--751},
  year    = {2019}
}
```
