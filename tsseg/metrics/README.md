# Metrics

This module provides evaluation metrics for time series segmentation. All metrics inherit from `BaseMetric` and expose a common `compute(y_true, y_pred)` interface returning a dictionary with at least a `score` key.

## Change-Point Detection Metrics

`F1Score`, `Covering`, `BidirectionalCovering` and `GaussianF1Score` need the
series length $T$. Pass it explicitly, and the change points may include or
omit the boundaries `0` and `T` (detectors return them without):

```python
from tsseg.metrics import F1Score

F1Score(margin=5).compute([300, 700], [300], n_timepoints=1000)
# {'score': 0.667, 'precision': 1.0, 'recall': 0.5}
```

Use the sample count of the original series, including any unscored samples.
Alternatively, pass two one-dimensional label sequences of the same length
with `convert_labels_to_segments=True`. For compatibility, the four
length-dependent metrics still emit a `UserWarning` and infer the length from
the supplied change points when it is omitted. An interior change can then be
treated as the endpoint. See the evaluation guide for the legacy rules and
which scores to recompute. [Evaluation guide](../../docs/evaluation.rst)

### F1 Score

Standard margin-based F1 for change-point detection. A predicted change point is considered a true positive if it falls within a fixed tolerance window of a ground-truth change point.

### Hausdorff Distance

Worst-case deviation between the set of true and predicted change points: the
largest distance from a change point of one set to the nearest one of the
other set. It does not need the series length, but takes `n_timepoints` and
`convert_labels_to_segments=True` like the metrics above: only the change
points inside the series are then compared, the boundaries `0` and `T` being
set aside (as in `ruptures.metrics.hausdorff`), so
`compute([300, 700], [300], n_timepoints=1000)` and
`compute([0, 300, 700, 1000], [0, 300, 1000], n_timepoints=1000)` both give
400. Without either, the two lists are compared as given, boundaries
included (300 for the second call). If either set has no change point to
compare, the distance is infinite.

### Gaussian F1 Score

A soft alternative to the margin-based F1. Instead of a binary tolerance window, predictions are rewarded according to a Gaussian kernel centred on each true change point:

$$
G(p) = \exp\!\left( -\frac{(p - c)^2}{2\sigma^2} \right), \qquad \sigma = \alpha \cdot T
$$

where $T$ is the series length and $\alpha$ (default 0.01) controls the width. Each prediction is paired with at most one true change point, and each true change point with at most one prediction, so that the total reward $W$ is maximal (optimal assignment with `scipy.optimize.linear_sum_assignment`). Soft precision ($W / |P|$) and recall ($W / |C|$) are computed from that reward. The Gaussian F1 is their harmonic mean. The width is clamped by `min_sigma`, which must be positive; `sigma_fraction` must be non-negative.

**Advantages over classic F1:**
- Eliminates the arbitrary tolerance hyperparameter.
- Smooth partial credit instead of binary accept/reject.

```python
from tsseg.metrics import GaussianF1Score

metric = GaussianF1Score()
result = metric.compute(y_true=[250], y_pred=[260], n_timepoints=500)
# sigma = 0.01 * 500 = 5 points, so a 10-point offset is worth exp(-2):
# {'score': 0.135, 'precision': 0.135, 'recall': 0.135, 'matched_weight': 0.135}
```

### Bidirectional Covering

Extends the classical covering metric by measuring overlap in both directions:

- **Ground-truth coverage** $C_\text{GT}$: how well each true segment is covered by predictions.
- **Prediction coverage** $C_\text{Pred}$: how well each predicted segment is covered by the ground truth.

For segment sets $\mathcal{S}$ and $\mathcal{T}$, the directional covering is:

$$
\mathrm{Cover}(\mathcal{S} \to \mathcal{T}) = \frac{\sum_{s \in \mathcal{S}} |s| \max_{t \in \mathcal{T}} \mathrm{IoU}(s, t)}{\sum_{s \in \mathcal{S}} |s|}
$$

The two directions are aggregated with a configurable strategy: `harmonic` (default), `geometric`, `arithmetic`, or `min`.

```python
from tsseg.metrics import BidirectionalCovering

metric = BidirectionalCovering()
result = metric.compute(y_true=[50, 120], y_pred=[60, 180], n_timepoints=200)
# {'score': 0.547, 'ground_truth_covering': 0.541, 'prediction_covering': 0.552}
```

### Covering

Classical (unidirectional) covering score measuring ground-truth coverage only.

## Online Detection Metrics

`OnlineF1Score(max_delay=D)` compares true change point indices (without 0 or
the series length) against an `EVENT_DTYPE` event log, with the observed
length passed as `n_timepoints=n`. An alarm matches the latest true change
only when its detection time is at or after that change and strictly before
both its deadline `c + D` and the next change. Only the first eligible alarm
matches; early, late and duplicate alarms are false positives. Event scores
are ignored, including NaN; tied detection times keep emission order.

```python
from tsseg.algorithms.base_online import make_events
from tsseg.metrics import OnlineF1Score

events = make_events([9, 19, 29], [12, 23, 36])
result = OnlineF1Score(max_delay=5)([10, 20, 30], events, n_timepoints=100)
# score=2/3, precision=2/3, recall=2/3, mean_delay=2.5,
# median_delay=2.5, false_alarms_per_10000=100, mean_localization_error=1.
```

For a detector used with `update`, pass `detector.events_` and
`n_timepoints=detector.n_seen_`. Delay is `detection_time - true_change`;
localization error is `abs(position - true_change)`, averaged over matches.
Delay and localization summaries are NaN without matches. F1, precision and
recall are 1 when both inputs are empty and 0 when just one is empty. The
false-alarm rate uses the entire observed duration, including warm-up.
`max_delay` must be a positive integer; its upper bound is excluded.

## State Detection Metrics

### Adapted from scikit-learn

The following metrics are standard clustering measures adapted from [scikit-learn](https://scikit-learn.org/stable/modules/clustering.html#clustering-performance-evaluation) for the time series segmentation setting:

| Metric | Description |
|---|---|
| `AdjustedRandIndex` | [Adjusted Rand Index](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html) – Rand index adjusted for chance |
| `AdjustedMutualInformation` | [Adjusted Mutual Information](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_mutual_info_score.html) – Mutual information adjusted for chance |
| `NormalizedMutualInformation` | [Normalised Mutual Information](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.normalized_mutual_info_score.html) – Normalised Mutual Information |

### Introduced in *Toward Interpretable Evaluation Measures for Time Series Segmentation*

The following metrics were introduced in [Toward Interpretable Evaluation Measures for Time Series Segmentation](https://arxiv.org/abs/2510.23261) (NeurIPS 2025). They address key shortcomings of existing point-based measures by accounting for the temporal structure of segmentation errors.

| Metric | Description |
|---|---|
| `WeightedAdjustedRandIndex` | **WARI** – a temporal-aware extension of ARI that weights errors by their position within segments, giving more importance to errors that disrupt the temporal structure of the segmentation |
| `WeightedNormalizedMutualInformation` | **WNMI** – a temporal-aware extension of NMI using the same positional weighting scheme as WARI |
| `StateMatchingScore` | **SMS** – an interpretable metric that uses Hungarian matching to align predicted and true states, then identifies and scores four distinct types of segmentation errors (delay, transition, isolation, missed), allowing error-specific weighting |
