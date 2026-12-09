# E-Agglo (E-Agglomerative)

Non-parametric hierarchical agglomerative algorithm for multiple change point
analysis. Merges adjacent clusters greedily to maximise a goodness-of-fit
statistic, the sum of the energy divergences between adjacent clusters, and
keeps the segmentation with the largest statistic along the merging sequence.

## Key properties

- Type: change point detection
- Unsupervised: the number of change points maximises the (optionally
  penalised) goodness-of-fit statistic; from one cluster per point it
  usually over-segments, see the class docstring
- Non-parametric
- Univariate and multivariate
- O(n^2) time; O(m^2) memory for m initial clusters (O(n^2) by default)
- Uses numba for acceleration

The quadratic distance initialisation and candidate-merge scans run inside
Numba, including the initial block distances. Compilation adds a cost to the
first fit. Initial blocks reduce the clustering matrices and number of merge
candidates, but the exact initialisation still compares all observations and
therefore remains quadratic in the series length.

See the [detector guide](../../../docs/detectors/eagglo.rst) for the differences
between the paper and the inherited `ecp` statistic, and diagnostics on
motion-capture data.

The guide also describes a calibrated profile on the nine bundled MoCap
trials: per-channel z-normalisation, `alpha=0.5`, initial blocks of 200 and no
penalty.
Mean BiCovering is 0.718, against 0.272 with the defaults; leave-one-trial-out
selection of the hyperparameters gives 0.688. This is a MoCap profile with
coarse boundary resolution, not a change to the constructor defaults.

## Implementation

Adapted from the aeon toolkit, which itself is a Python port of the R `ecp`
package.

- Origin: adapted from aeon
- Licence: BSD 3-Clause (aeon toolkit)
- Licence file: `LICENSE` in this directory

Differences from `ecp`: among equal statistics, the later step of the merging
sequence (fewer change points) is kept, where `ecp` keeps the first (one
cluster per time point on a constant series); a single remaining cluster that
wraps around the end of the series gives no change point.

## Citation

```bibtex
@article{matteson2014nonparametric,
  title   = {A Nonparametric Approach for Multiple Change Point Analysis of
             Multivariate Data},
  author  = {Matteson, David S. and James, Nicholas A.},
  journal = {Journal of the American Statistical Association},
  volume  = {109},
  number  = {505},
  pages   = {334--345},
  year    = {2014}
}
```
