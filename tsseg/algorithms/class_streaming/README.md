# ClaSS (Classification Score Stream)

Online change point detection. ClaSS keeps a sliding
window of the last `sliding_window_size` points, maintains the k nearest
neighbours of its subsequences point by point, scores the splits of the
window after the last change point with a self-supervised k-NN classifier
(ClaSP profile, macro F1) and reports the best split when a rank-sum test is
significant.

- Type: change point detection, online (`capability:online`, `update` API of
  `tsseg.algorithms.base_online.BaseOnlineSegmenter`)
- Non-guided; univariate and multivariate (one ClaSS per channel)
- Detector class: `ClaSSDetector` (in `detector.py`)

## Origin

- Paper: A. Ermshaus, P. Schäfer and U. Leser, *Raising the ClaSS of
  Streaming Time Series Segmentation*, PVLDB 17(8):1953–1966, 2024.
- Code: [claspy](https://github.com/ermshaua/claspy) 0.2.8,
  `claspy/streaming` (`clasp.py`, `nearest_neighbour.py`, `segmentation.py`;
  identical in 0.2.7 and 0.2.8). The authors' experiment code is
  [classification-score-stream](https://github.com/ermshaua/classification-score-stream).
- Licence: BSD-3-Clause, Copyright (c) 2023, Arik Ermshaus (`LICENSE` in this
  directory).

## File layout

| File | Content |
|---|---|
| `detector.py` | `ClaSSDetector`, tsseg's wrapper (events, warm-up at the end of a finite series) |
| `streaming_segmentation.py` | `StreamingClaSPSegmentation` (claspy `streaming/segmentation.py`) |
| `streaming_knn.py` | `StreamingKSubsequenceNeighbours` (claspy `streaming/nearest_neighbour.py`) and `roll_array` (claspy `utils.py`) |
| `streaming_clasp.py` | `ClaSS` profile and streaming scores (claspy `streaming/clasp.py`) |

## Changes from claspy

- Imports point to the batch ClaSP code already vendored in
  `tsseg/algorithms/clap/` (claspy's `clasp.py`, `nearest_neighbour.py`,
  `distance.py`, `utils.py`, `window_size.py`, `validation.py`). Its
  behavioural changes (thread count resolution, ClaSS runs single-threaded;
  a p-value of 1 when a rank-sum sample is empty) left the change points and
  detection times of ClaSS equal to claspy's in tests (2026-11-29, before the
  split rule below).
- Split rule of the authors' code (ermshaua/classification-score-stream,
  commit `704b3de`, `src/clazz/segmentation.py`, `run`), in
  `StreamingClaSPSegmentation.update`: the change point is the profile
  `argmax + window_size` before the edge checks, so a maximum whose change
  point lies within `5 * window_size` of the window edge is rejected, and the
  next segment starts at the reported change point. claspy added
  `window_size` to the logged position only: its edge check never fired, a
  change that had just entered the window was placed early (29 to 111 points
  at `window_size` 42 to 74 on sine-to-noise tests), and the next segment
  started `window_size` points before the reported change point. The
  reported position formula is unchanged.
- `StreamingClaSPSegmentation.plot` (matplotlib) removed.
- Code formatted with ruff.
- The wrapper always runs claspy with `log_cps=True` (global positions) and
  records, for each change point, the index of the point whose `update`
  emitted it. When `predict` reaches the end of a series before the warm-up
  is complete, it learns the subsequence width on the points seen and
  segments them, as the authors' evaluation does (`n_prerun =
  min(10_000, n)` in their `benchmark/utils.py`).

## Differences from the paper

- Significance test: claspy uses all the cross-validated labels of the
  window; the paper resamples 1,000 labels with replacement (Section 3.3).
  claspy also splits the labels at the profile argmax, where the authors'
  code splits them at the change point (`argmax + window_size`) and leaves
  out the `window_size` labels after it. claspy's test is kept.
- `score="accuracy"` has no effect in claspy (the profile always uses the
  macro F1 score): the wrapper does not expose `score`.
- `k_neighbours >= excl_radius` makes claspy fail at the first scoring; the
  wrapper raises when the stream starts.
- Shared with the authors' code, not in the paper: splits searched every
  `jump` points and at least `5 * window_size` from the window edges; the
  last k-NN slot is never replaced by a newer subsequence; the k-NN search
  starts at the last change point; sigma below 1e-3 is set to 1.
- Scores are not logged by claspy: event scores are `NaN`.

## Reproduction

`tests/reproduction/test_class_tssb.py` (marker `reproduction`): mean
Covering 0.848 on the 75 TSSB series with the defaults (claspy: 0.838); the
authors' code scores 0.807 (their per-series results,
`experiments/competitor_TSSB/ClaSS.csv.gz`). The paper reports 81.2% over
TSSB and UTSA together (Table 3).

## BibTeX

```bibtex
@article{ermshaus2024class,
  title   = {Raising the {ClaSS} of Streaming Time Series Segmentation},
  author  = {Ermshaus, Arik and Sch{\"a}fer, Patrick and Leser, Ulf},
  journal = {Proceedings of the VLDB Endowment},
  volume  = {17},
  number  = {8},
  pages   = {1953--1966},
  year    = {2024},
  doi     = {10.14778/3659437.3659450}
}
```
