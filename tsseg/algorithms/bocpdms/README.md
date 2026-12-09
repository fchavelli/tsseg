# BOCPDMS (Bayesian online change point detection with model selection)

Online detector `BOCPDMSDetector`: the joint posterior of the run length and of
the model of the current segment over a universe of conjugate Bayesian
autoregressions (BAR) or vector autoregressions (BVAR), with the MAP
segmentation of Fearnhead and Liu (2007) extended at each point.

## Origin

- Paper: J. Knoblauch and T. Damoulas, "Spatio-temporal Bayesian on-line
  changepoint detection with model selection", ICML 2018, PMLR 80:2718-2727,
  arXiv:1805.05383.
- Official code: https://github.com/alan-turing-institute/bocpdms (commit
  `f2dbdb51bf55c0a3698988b53b77e9edf7449794`), MIT License, Copyright (c) 2018
  The Alan Turing Institute; see `LICENSE` in this folder.
- `_core.py` is a NumPy rewrite of the recursion of `detector.py`,
  `probability_model.py` and `BVAR_NIG.py` (Normal-inverse-Gamma BVAR models
  with own-lag or unrestricted neighbourhoods, keep-K pruning, MAP
  segmentation). Deviations and the emission rule are documented in the
  docstring of `BOCPDMSDetector` and in `docs/detectors/bocpdms.rst`.

## Not ported

Online hyperparameter optimisation (Section 4, eq. 12), the robust variant
with beta-divergences (RBOCPDMS, Knoblauch, Jewson and Damoulas, NeurIPS 2018,
code at https://github.com/alan-turing-institute/rbocpdms, MIT), spatially
structured BVARs, exogenous regressors, predictions and Bayes factors.

## BibTeX

```bibtex
@inproceedings{knoblauch2018spatio,
  title     = {Spatio-temporal {B}ayesian On-line Changepoint Detection with Model Selection},
  author    = {Knoblauch, Jeremias and Damoulas, Theodoros},
  booktitle = {Proceedings of the 35th International Conference on Machine Learning},
  series    = {Proceedings of Machine Learning Research},
  volume    = {80},
  pages     = {2718--2727},
  year      = {2018},
}
```
