# NEWMA (online, model-free)

`NEWMADetector`: online change point detection by comparing two
exponentially weighted moving averages of random Fourier features of a
Gaussian kernel, with a fast and a slow forgetting factor (No-prior-knowledge
EWMA). Their distance approximates the maximum mean discrepancy between the
last `window_size` points and older ones; a change is flagged when it crosses
an adaptive threshold.

## Origin

- Paper: N. Keriven, D. Garreau and I. Poli, "NEWMA: a new method for
  scalable model-free online change-point detection", IEEE Transactions on
  Signal Processing 68:3168-3179, 2020, arXiv:1805.08061 (v4 used).
- Implementation: reimplemented in tsseg from the paper only (Algorithm 3,
  Sections 3.3, 4 and 5.3). The authors' repository (lightonai/newma) has no
  licence: its code was not consulted nor reused.
- Licence: AGPL-3.0-only, as tsseg.

## Defaults and sources

- `window_size=250`: synthetic experiment of the paper (Section 6.2).
- Forgetting factors: heuristic of Section 3.3 from `window_size`
  (`Lambda* = 0.00811`, `lambda* = 0.00157` for 250; the paper's Figure 10
  reports `Lambda* = 0.00606`, which the formula as written does not give).
- `n_features`: `ceil((Lambda + lambda)**-2 / 4)` (Section 6.2).
- Bandwidth: median trick on the warm-up points (Section 4.2).
- Adaptive threshold (Section 5.3, Figure 7), `threshold_coef=1.64` (the
  paper's example); its rate `adaptive_rate` defaults to `lambda` (not given
  by the paper).
- Warm-up of `2 * window_size` points (tsseg's choice, from Section 3.3).

## Citation

```bibtex
@article{keriven2020newma,
  title   = {{NEWMA}: a new method for scalable model-free online change-point detection},
  author  = {Keriven, Nicolas and Garreau, Damien and Poli, Iacopo},
  journal = {IEEE Transactions on Signal Processing},
  volume  = {68},
  pages   = {3168--3179},
  year    = {2020},
  doi     = {10.1109/TSP.2020.2990597}
}
```
