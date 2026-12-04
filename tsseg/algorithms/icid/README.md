# iCID (Isolation Distributional Kernel Change Interval Detection)

Change point detection based on isolation distributional kernels. Transforms
the time series through an aNNEspace embedding, computes a dissimilarity score
between consecutive non-overlapping windows, automatically selects the
isolation parameter psi, and applies adaptive thresholding to emit change points.

In tsseg, `window_size` is both the block length and the stride. Blocks start
at 0, and the final block may be shorter. Each block's mean embedding is
compared with the previous block's mean; its cosine-distance score is
repeated over every sample in the block (the first block's raw score is zero).
The scores are min-max scaled before thresholding. Reported change points
start above-threshold runs and therefore lie on this block grid.

## Key properties

- Type: change point detection
- Fully unsupervised (automatic psi selection and adaptive threshold)
- Univariate and multivariate
- Uses sklearn for nearest-neighbour computations

## Implementation

Adapted from the original MATLAB implementation by Yang Cao (Deakin University).

- Origin: adapted from MATLAB iCID
- Source: https://github.com/IsolationKernel/iCID
- Licence: GPLv3 (Copyright (c) 2023, Yang Cao, Deakin University)
- Licence file: `LICENSE` in this directory

## Citation

```bibtex
@article{cao2024icid,
  title   = {Detecting Change Intervals with Isolation Distributional Kernel},
  author  = {Cao, Yang and Zhu, Ye and Ting, Kai Ming and Salim, Flora and
             Li, Hong Xian and Yang, Luxing and Li, Gang},
  journal = {Journal of Artificial Intelligence Research},
  volume  = {79},
  pages   = {273--306},
  year    = {2024}
}
```
