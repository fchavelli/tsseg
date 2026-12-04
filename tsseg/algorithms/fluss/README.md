# FLUSS (Fast Low-cost Unipotent Semantic Segmentation)

Matrix-profile-based semantic segmentation. Computes the Matrix Profile, derives
an Arc Curve (corrected for regime-change bias), and detects segmentation
boundaries at the valleys of this curve.

## Key properties

- Type: change point detection
- Semi-supervised (`n_segments`) or unsupervised (`n_segments=None`)
- Univariate and multivariate
- Requires the `stumpy` library (`pip install "tsseg[fluss]"`)

## Usage

`n_segments=K + 1` requests at most `K` change points; `n_segments=1`
returns none. The default, `n_segments=2`, requests at most one change point.
The detector can return fewer when the corrected arc curve has too few
minima below 1 outside the exclusion zones. To select minima below
`threshold` instead, set `n_segments=None`; `threshold` is only used in
that mode.

```python
import numpy as np
from tsseg.algorithms import FLUSSDetector

t = np.arange(200)
x = np.concatenate([np.sin(t / 5), np.sign(np.sin(t / 7)), np.sin(t / 3)])
x += 0.1 * np.random.default_rng(0).normal(size=x.size)

# Three segments: up to two change-point indices.
change_points = FLUSSDetector(window_size=20, n_segments=3).fit_predict(x)

# Unknown count: keep corrected-arc-curve minima below the threshold.
change_points = FLUSSDetector(
    window_size=20, n_segments=None, threshold=0.2
).fit_predict(x)
```

## Implementation

Wrapper around the `stumpy` library's FLUSS implementation. The detector
handles multivariate input by applying FLUSS per channel and aggregating the
change points (`multivariate_strategy="ensembling"`, default), by applying it
to the L2 norm of the channels (`"l2"`), or by averaging the corrected arc
curves of the channels before extracting the change points (`"cac_mean"`,
the multivariate FLUSS of Gharghabi et al. 2019, section 3.4).

`FLOSSDetector` (`online.py`) is the online counterpart (FLOSS, same
paper, Section III-C): one `stumpy.floss` stream per channel over a sliding
window, the mean of their one-directional corrected arc curves, and the
regime extraction of FLUSS below `threshold` on the curve of each window,
restricted to points past the exclusion zone of the last change point (the
rule of the FLOSS wrapper of Ermshaus et al., PVLDB 2024, made
append-only). Online API: `update`, see the documentation page.

- Origin: wrapper around stumpy
- Licence: BSD 3-Clause (stumpy, https://github.com/TDAmeritrade/stumpy)

## Citation

```bibtex
@inproceedings{gharghabi2017matrix,
  title     = {Matrix Profile {VIII}: Domain Agnostic Online Semantic
               Segmentation at Superhuman Performance Levels},
  author    = {Gharghabi, Shaghayegh and Ding, Yifei and Yeh, Chin-Chia Michael
               and Kamgar, Kaveh and Ulanova, Liudmila and Keogh, Eamonn},
  booktitle = {IEEE International Conference on Data Mining (ICDM)},
  pages     = {117--126},
  year      = {2017}
}

@article{gharghabi2019domain,
  title   = {Domain Agnostic Online Semantic Segmentation for
             Multi-Dimensional Time Series},
  author  = {Gharghabi, Shaghayegh and Yeh, Chin-Chia Michael and Ding, Yifei
             and Ding, Wei and Hibbing, Paul and LaMunion, Samuel and Kaplan,
             Andrew and Crouter, Scott E. and Keogh, Eamonn},
  journal = {Data Mining and Knowledge Discovery},
  volume  = {33},
  number  = {1},
  pages   = {96--130},
  year    = {2019},
  doi     = {10.1007/s10618-018-0589-3}
}
```
