# SNLDS (Switching Non-Linear Dynamical System)

Learns discrete regimes with a switching non-linear dynamical system trained by
collapsed amortized variational inference (CAVI-SNLDS). Each regime has its own
MLP transition on a continuous latent state; the discrete states are integrated
out with the forward-backward algorithm, and each time step gets the regime of
highest posterior probability.

## Key properties

- **Experimental**: a historical pilot, before the objective and covariance
  corrections, scored below a random segmentation on 54 series of TSB-SEG
  (labels changed about 200 times too often). Benchmark quality of the corrected
  implementation has not been established.

- Type: state detection
- Semi-supervised (`n_states` is the number of regimes)
- Univariate and multivariate
- Requires TensorFlow, TensorFlow Probability and `tf-keras` (`pip install tsseg[snlds]`)
- Slow: about 0.1 s per gradient step on one CPU thread with the defaults
- Reproducible with an integer `random_state` (default 42): it fixes the
  initial weights, the training windows and the posterior samples, drawn with
  per-step stateless seeds (see the class docstring)

## Implementation

`detector.py` is a tsseg wrapper. The model code in `vendor/` is the authors'
TensorFlow code.

- Origin: https://github.com/google-research/google-research/tree/5b09c22d73a9d35eb6c5d2a99b95677a45053466/snlds
  (`forward_backward_algo.py`, `model_base.py`, `model_cavi_snlds.py`, `utils.py`,
  `examples/config_utils.py`)
- Changes: relative imports; Keras 3 compatible initial states (including LSTM)
  and calls of the posterior RNN; destination-state indexing of the expected
  complete-data score; exact collapsed objectives using forward normalizers;
  tracked Gaussian scale parameters transformed inside the training graph;
  posterior samples of the inference network drawn with per-step stateless
  seeds. Each modified file says so in its header.
- Licence: Apache License 2.0 (Copyright The Google Research Authors)
- Licence file: `vendor/LICENSE`

Training runs on random windows of the series, by default at a learning rate
of 1e-3 without temperature annealing or cross-entropy regulariser, as in the
paper's bouncing ball experiment. When switched on, both follow the schedule
of the paper's Reacher experiment, scaled to `n_train_steps` (see the class
docstring).

The wrapper uses a forward inference RNN without the paper's bidirectional
encoder, and fits one series rather than a collection of trajectories. The
documentation page records the numerical audit, runtime costs and remaining
limitations. These differences prevent treating this wrapper as a reproduction
of the paper's reported performance.

## Citation

```bibtex
@inproceedings{dong2020collapsed,
  title     = {Collapsed Amortized Variational Inference for Switching Nonlinear Dynamical Systems},
  author    = {Dong, Zhe and Seybold, Bryan and Murphy, Kevin and Bui, Hung},
  booktitle = {Proceedings of the 37th International Conference on Machine Learning},
  series    = {Proceedings of Machine Learning Research},
  volume    = {119},
  pages     = {2638--2647},
  year      = {2020}
}
```
