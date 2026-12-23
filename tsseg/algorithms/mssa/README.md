# mSSA-CPD

Online change point detection by multivariate singular spectrum analysis: a
CUSUM of the distance of the last lagged vectors of every channel to the
subspace of a base matrix of past data.

## Key properties

- Type: change point detection, online (`update` API)
- Unsupervised (CUSUM threshold, no number of change points)
- Univariate and multivariate (stacked Page matrix, one subspace shared by
  the channels)
- Detects changes of the linear dynamics (frequency, shape, amplitude)
- Restarts with a new base matrix at each detected change

## Algorithm overview

The first `base_size` points of every channel are cut into non-overlapping
lagged vectors of length `lag` (Page matrices), concatenated into the base
matrix; its `k` leading left singular vectors span the pre-change subspace.
At each new point, the score is the squared distance of the last `lag` points
of every channel to that subspace minus a shift `c`, and the CUSUM statistic
`y = max(y + score, 0)` is compared with a threshold `h`. mSSA (Algorithm 1)
keeps the base matrix of each run; mSSA-MW (Algorithm 2, the default)
re-estimates it at each point from the `base_size` points that end `lag`
points earlier. `k`, `c` and `h` are estimated on each base matrix by the
paper's data-driven procedure (energy rule, noise variance, 10-fold
cross-validation), unless given.

## Origin

- Paper: A. Alanqary, A. Alomar and D. Shah, *Change Point Detection via
  Multivariate Singular Spectrum Analysis*, Advances in Neural Information
  Processing Systems 34 (NeurIPS 2021), pp. 23218-23230; Algorithms 1 and 2
  and the parameter rules are in its supplementary material (Appendices C
  and D.1).
- Source: `detector.py` is reimplemented from the paper only (AGPL-3.0-only,
  like tsseg). The authors' repository (https://github.com/ArwaAlanqary/mSSA_cpd)
  has no licence, so its code was neither read nor reused.

## Not included

The heuristic of Section 3.3 that grows the base until the effective rank of
the base matrix stops changing (`base_size` is fixed), the grid search of the
paper's "best" results and the lag factors 0.7 and 0.3 of Appendix D.1 (pass
`lag`).

## Citation

```bibtex
@inproceedings{alanqary2021change,
  title     = {Change Point Detection via Multivariate Singular Spectrum Analysis},
  author    = {Alanqary, Arwa and Alomar, Abdullah and Shah, Devavrat},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {34},
  pages     = {23218--23230},
  year      = {2021}
}
```
