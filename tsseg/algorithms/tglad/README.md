# tGLAD

Change point detection by comparing the conditional independence graphs of
sliding windows. The score of a window is the absolute second difference, across
windows, of the sum of its partial correlations; the start of each window whose
score reaches `threshold` is a change point.

## Key properties

- Type: change point detection
- Unsupervised (threshold-based)
- Multivariate; univariate series are accepted with a fallback summary that is
  not in the papers and over-segments (see the documentation page)
- One small network per batch of windows, trained without labels (2000 epochs by
  default); deterministic for a given `random_state`
- Requires PyTorch

## Implementation

- `_core.py`: the uGLAD solver, in PyTorch. Unrolled alternating minimisation of
  the graphical lasso with learned thresholds and penalties (GLAD, eq. 6 to 8 and
  Algorithm 1), trained on the multitask loss of uGLAD (eq. 5 and 7).
- `detector.py`: windows, correlation matrices, scores (tGLAD, Section 3.2) and
  the choice of the change points.
- Origin: new code, written from the three papers below. No code of the authors'
  repositories, which are under a licence that excludes commercial use, is
  bundled or adapted.

## Citation

```bibtex
@article{imani2023uglad,
  title   = {Are {uGLAD}? Time will tell!},
  author  = {Imani, Shima and Shrivastava, Harsh},
  journal = {arXiv preprint arXiv:2303.11647},
  year    = {2023}
}
@article{shrivastava2022uglad,
  title   = {{uGLAD}: Sparse graph recovery by optimizing deep unrolled networks},
  author  = {Shrivastava, Harsh and Chajewska, Urszula and Abraham, Robin and Chen, Xinshi},
  journal = {arXiv preprint arXiv:2205.11610},
  year    = {2022}
}
@inproceedings{shrivastava2020glad,
  title     = {{GLAD}: Learning Sparse Graph Recovery},
  author    = {Shrivastava, Harsh and Chen, Xinshi and Chen, Binghong and Lan, Guanghui and Aluru, Srinivas and Liu, Han and Song, Le},
  booktitle = {International Conference on Learning Representations},
  year      = {2020}
}
```
