# KL-CPD

Kernel change-point detection with auxiliary deep generative models (Chang,
Li, Yang and Póczos, ICLR 2019). Each time is scored by the squared MMD
between the past and the future window, computed on the hidden states of a
GRU encoder (a deep kernel). The kernel is learned on the series itself,
without labels, against a GRU generator of surrogate future windows, so as to
maximise a lower bound of the test power; change points are peaks of the
score.

## Key properties

- Type: change point detection
- Unsupervised (peaks above `threshold`) or semi-supervised (`n_cps`)
- Univariate and multivariate
- Requires PyTorch (`pip install tsseg[torch]`); trains on CPU at every
  `predict`

## Implementation

- Origin: port of the official code (`klcpd.py`, `mmd_util.py`, `optim.py`,
  `data_loader.py`; https://github.com/OctoberChang/klcpd_code, commit
  `b3a32ee`, Python 2.7 and PyTorch 0.2) to current PyTorch. BSD 3-Clause
  licence; its notice is kept in `LICENSE` in this directory.
- `_core.py`: the generator and kernel networks, the median heuristic, the
  MMD (exact kernel, and the official random-feature estimate kept as its
  reference), the training loop and the scoring of window pairs
- `detector.py`: `KLCPDDetector`, scaling, windows, peak selection
- Defaults are the paper's where it gives them (window 25, 10 GRU units),
  otherwise the official code's (λ = 1 and batch 64 of its experiment script,
  β = 1e-3, clipping 0.1, 5 kernel updates per generator update, Adam at
  3e-4). The class docstring lists the departures: exact kernel MMD instead
  of random features, fewer training passes by default, equal past and future
  windows, kernel/generator alternation across passes on series too short
  for the code's per-pass alternation to update the generator, training and
  scoring on the whole series, peak selection (tsseg choices).
- Licence: AGPL-3.0 for tsseg, BSD 3-Clause for the ported code (`LICENSE`)

## Citation

```bibtex
@inproceedings{chang2019kernel,
  title     = {Kernel Change-point Detection with Auxiliary Deep Generative Models},
  author    = {Chang, Wei-Cheng and Li, Chun-Liang and Yang, Yiming and P{\'o}czos, Barnab{\'a}s},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2019},
  url       = {https://openreview.net/forum?id=r1GbfhRqF7}
}
```
