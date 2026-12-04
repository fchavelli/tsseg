# Random Detector

Baseline detector that draws uniformly random change-point positions and assigns
random state labels to the resulting segments. Useful for sanity-checking the
benchmark pipeline and providing a simple reference for detection performance.

## Key properties

- Type: state detection (returns dense labels)
- Semi-supervised (`semi_supervised=True`, with both `n_change_points` and
  `n_states`) or unsupervised (the default, which ignores both count parameters)
- Univariate and multivariate

`n_states` controls the available state labels; not every state needs to occur.
The returned array contains one label per time point. Sampled change-point
indices are available in `breakpoints_`. See the
[usage examples](https://fchavelli.github.io/tsseg/detectors/random.html#usage)
for both modes.

## Implementation

- Origin: new code
