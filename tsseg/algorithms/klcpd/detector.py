# SPDX-License-Identifier: AGPL-3.0-only AND BSD-3-Clause
"""KL-CPD change-point detector (Chang, Li, Yang and Poczos, ICLR 2019)."""

from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks

from ..base import BaseSegmenter
from ..param_schema import Closed, DataDependent, Interval, ParamDef

__all__ = ["KLCPDDetector"]


class KLCPDDetector(BaseSegmenter):
    r"""Kernel change-point detection with an auxiliary deep generative model.

    Each time :math:`t` is scored by the squared maximum mean discrepancy
    (MMD) between the past window :math:`X^{(l)} = \{x_{t-w}, \dots,
    x_{t-1}\}` and the future window :math:`X^{(r)} = \{x_t, \dots,
    x_{t+w-1}\}`, computed on the hidden states of a GRU encoder
    :math:`f_\phi` with a mixture of Gaussian kernels. The encoder (the
    "deep kernel") is learned on the series itself, without labels, so as to
    maximise a lower bound of the test power (eq. 8 of the paper): it
    maximises the MMD between the future windows and surrogate future windows
    drawn from a GRU generator :math:`g_\theta` conditioned on the past
    window, minus ``lambda_real`` times the MMD between consecutive real
    windows (type-I error) and ``lambda_ae`` times the reconstruction error
    of a GRU decoder :math:`F_\psi`; the generator minimises the first MMD.
    Change points are peaks of the score.

    Parameters
    ----------
    window_size : int, default=25
        Length :math:`w` of the past and of the future windows. Paper value
        (Appendix B.4); the official code fixes the past window at 25 points.
    hidden_dim : int, default=10
        Number :math:`d_h` of hidden units of every GRU. Paper value.
    lambda_real : float, default=1.0
        Weight :math:`\lambda` of the MMD between consecutive real windows.
        Value of the official experiment script (``run_klcpd.py``); the paper
        tunes it in :math:`\{0.1, 1, 10\}` on labels, the training script's
        own default is 0.1.
    lambda_ae : float, default=1e-3
        Weight :math:`\beta` of the reconstruction error. Official code value;
        the paper tunes it in :math:`\{10^{-3}, 10^{-1}, 1, 10\}`.
    weight_clip : float, default=0.1
        The encoder weights are clipped to ``[-weight_clip, weight_clip]``
        (Algorithm 1). Official code value; the code clips before each kernel
        update rather than after it, as here.
    critic_iters : int, default=5
        Number :math:`n_c` of kernel updates per generator update. Official
        code value.
    max_epochs : int, default=100
        Number of passes over the windows of the series. The official
        experiment script uses 2,000 passes on series of about 500 training
        windows; see Notes for the cost.
    batch_size : int, default=64
        Number of window pairs per update. Official experiment script value.
    learning_rate : float, default=3e-4
        Adam learning rate of both networks. Official code value.
    n_cps : int or None, default=None
        Number of change points to return (guided mode): the ``n_cps`` highest
        peaks of the score at least ``min_distance`` apart, or fewer if the
        score has fewer peaks. ``None`` keeps the peaks above ``threshold``.
    threshold : float, default=5.0
        Unsupervised mode: a peak is kept when its score exceeds the median of
        the score by ``threshold`` robust standard deviations (1.4826 times
        the median absolute deviation). Not from the paper, which evaluates
        the score over all thresholds (ROC curves); see Notes.
    min_distance : int or None, default=None
        Minimum number of points between two change points: of two peaks
        closer than that, the higher one is kept. ``None`` uses
        ``window_size``.
    random_state : int or None, default=None
        Seed of the network initialisation, the minibatches and the generator
        noise. ``None`` uses 0, so the
        detector is deterministic by default.
    axis : int, default=0
        Time axis.

    Attributes
    ----------
    scores_ : np.ndarray of shape (n_timepoints,)
        Change-point score of the last series passed to ``predict``, ``nan``
        where a window does not fit (the first ``window_size`` points and the
        last ``window_size - 1``).

    Notes
    -----
    Port of the official code (https://github.com/OctoberChang/klcpd_code,
    commit ``b3a32ee``, BSD 3-Clause licence, Python 2.7 and PyTorch 0.2) to
    current PyTorch, CPU only. The networks, the losses, the optimisers
    (Adam for both networks, although Algorithm 1 names RMSProp for the
    kernel; gradients rescaled to a total norm of at most 10), the weight
    clipping of the encoder only, the kernel and the stopping rule are the
    code's:

    - Each channel is first scaled to [0, 1] over the series, as in the paper
      (Section 5); a constant channel is set to 0.
    - The kernel is the sum of five Gaussian kernels with bandwidths
      ``m * (0.25, 0.5, 1, 2, 4)``, where ``m`` is the median squared distance
      between the scaled points (median heuristic): the code uses these
      squared distances as bandwidths, and computes them in the data space
      although the kernel compares GRU states. The code computes ``m`` on the
      first 30,000 points; tsseg uses 3,000 evenly spaced points beyond
      3,000.
    - The MMD is the biased estimate (V-statistic), as in the code; the paper
      writes the unbiased one (Sections 2.1 and 3.2). The code estimates it
      with 1,024 random Fourier features per bandwidth, drawn afresh for
      every estimate; tsseg computes it exactly, which is the expectation of
      the code's estimate, without its noise and about a hundred times
      faster on CPU.
    - Every 25 generator updates, the kernel is kept if the MMD between the
      past and future windows of the last minibatch is the lowest seen so
      far (the code saves its test predictions there); training stops early
      when that MMD falls below 1e-5. The scores use the kept kernel. The
      paper stops instead when the MMD between real and generated windows
      falls below a tolerance (Algorithm 1).

    tsseg's own choices: the past and future windows have the same length
    (the code fixes the past window at 25 points and varies the future one).
    As in the code, the alternation of kernel and generator updates restarts
    at every pass over the minibatches, and the generator update is skipped
    when the pass has no minibatch left for it; a series of at most
    ``critic_iters`` minibatches (320 window pairs, 369 points with the
    defaults) would then never train its generator, so for such a series the
    alternation runs across passes instead. The networks are trained on all
    the window pairs of the series to segment, and score the same pairs (the
    paper trains on the first 60 % of a series and scores the last 20 %).
    The score of the pair split at :math:`t` is placed at :math:`t`, the
    first point of the future window; the code pads the end of the series with a copy of its last
    ``window_size`` points to score the last points, tsseg leaves them
    undefined. The paper reports no rule to turn the score into change
    points: tsseg keeps the peaks ``min_distance`` apart that exceed
    ``threshold`` robust standard deviations above the median score, a
    scale-free rule because the learned kernel changes the scale of the
    score from series to series.

    The cost grows with ``max_epochs * n_timepoints``: about 0.4 s per pass
    over 1,000 points on two CPU threads, i.e. about 40 s with the defaults
    (the official experiments train for 2,000 passes).

    References
    ----------
    .. [1] W.-C. Chang, C.-L. Li, Y. Yang, B. Poczos. Kernel change-point
       detection with auxiliary deep generative models. ICLR 2019.
       https://openreview.net/forum?id=r1GbfhRqF7, arXiv:1901.06077.

    Examples
    --------
    >>> import numpy as np
    >>> from tsseg.algorithms import KLCPDDetector
    >>> rng = np.random.default_rng(0)
    >>> X = np.concatenate([rng.normal(0, 1, 300), rng.normal(3, 1, 300)])
    >>> KLCPDDetector(n_cps=1).fit_predict(X)  # doctest: +SKIP
    array([300])
    """

    _tags = {
        "capability:univariate": True,
        "capability:multivariate": True,
        "fit_is_empty": True,
        "returns_dense": True,
        "python_dependencies": ["torch"],
        "detector_type": "change_point_detection",
        "capability:unsupervised": True,
        "capability:semi_supervised": True,
    }

    _parameter_schema = {
        "window_size": ParamDef(
            constraint=Interval(int, 2, None, Closed.LEFT),
            description="Length of the past and future windows.",
        ),
        "hidden_dim": ParamDef(
            constraint=Interval(int, 1, None, Closed.LEFT),
            description="Hidden units of the GRUs.",
        ),
        "lambda_real": ParamDef(
            constraint=Interval(float, 0, None, Closed.LEFT),
            description="Weight of the MMD between consecutive real windows.",
        ),
        "lambda_ae": ParamDef(
            constraint=Interval(float, 0, None, Closed.LEFT),
            description="Weight of the reconstruction error.",
        ),
        "weight_clip": ParamDef(
            constraint=Interval(float, 0, None, Closed.NEITHER),
            description="Clipping bound of the encoder weights.",
        ),
        "critic_iters": ParamDef(
            constraint=Interval(int, 1, None, Closed.LEFT),
            description="Kernel updates per generator update.",
        ),
        "max_epochs": ParamDef(
            constraint=Interval(int, 1, None, Closed.LEFT),
            description="Passes over the window pairs.",
        ),
        "batch_size": ParamDef(
            constraint=Interval(int, 1, None, Closed.LEFT),
            description="Window pairs per update.",
        ),
        "learning_rate": ParamDef(
            constraint=Interval(float, 0, None, Closed.NEITHER),
            description="Adam learning rate.",
        ),
        "n_cps": ParamDef(
            constraint=Interval(int, 0, None, Closed.LEFT),
            description="Number of change points to return.",
            nullable=True,
        ),
        "threshold": ParamDef(
            constraint=Interval(float, None, None, Closed.NEITHER),
            description="Minimum peak height, in robust standard deviations.",
        ),
        "min_distance": ParamDef(
            constraint=Interval(int, 1, None, Closed.LEFT),
            description="Minimum number of points between change points.",
            nullable=True,
        ),
        "random_state": ParamDef(
            constraint=Interval(int, 0, None, Closed.LEFT),
            description="Seed of the random number generators.",
            nullable=True,
        ),
        "_cross_constraints": [
            DataDependent(
                "2 * window_size <= n_samples",
                "The series needs 2 * window_size points.",
            ),
        ],
    }

    def __init__(
        self,
        *,
        window_size: int = 25,
        hidden_dim: int = 10,
        lambda_real: float = 1.0,
        lambda_ae: float = 1e-3,
        weight_clip: float = 0.1,
        critic_iters: int = 5,
        max_epochs: int = 100,
        batch_size: int = 64,
        learning_rate: float = 3e-4,
        n_cps: int | None = None,
        threshold: float = 5.0,
        min_distance: int | None = None,
        random_state: int | None = None,
        axis: int = 0,
    ) -> None:
        self.window_size = window_size
        self.hidden_dim = hidden_dim
        self.lambda_real = lambda_real
        self.lambda_ae = lambda_ae
        self.weight_clip = weight_clip
        self.critic_iters = critic_iters
        self.max_epochs = max_epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.n_cps = n_cps
        self.threshold = threshold
        self.min_distance = min_distance
        self.random_state = random_state
        super().__init__(axis=axis)

    def _predict(self, X: np.ndarray) -> np.ndarray:
        import torch

        from ._core import median_heuristic, score_windows, train_klcpd, window_pairs

        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X[:, np.newaxis]
        n = X.shape[0]
        w = self.window_size
        scores = np.full(n, np.nan)
        self.scores_ = scores
        low = X.min(axis=0)
        span = X.max(axis=0) - low
        varies = span > 0
        if not np.any(varies):
            return np.empty(0, dtype=np.int64)
        Z = np.where(varies, (X - low) / np.where(varies, span, 1.0), 0.0)

        times = np.arange(w, n - w + 1)
        X_p, X_f = window_pairs(Z, times, w, w)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.random_state or 0)
            sigma = torch.tensor(median_heuristic(Z, beta=0.5), dtype=torch.float32)
            netD = train_klcpd(
                X_p,
                X_f,
                sigma,
                hidden_dim=self.hidden_dim,
                lambda_ae=self.lambda_ae,
                lambda_real=self.lambda_real,
                weight_clip=self.weight_clip,
                critic_iters=self.critic_iters,
                max_epochs=self.max_epochs,
                batch_size=self.batch_size,
                lr=self.learning_rate,
            )
            scores[times] = score_windows(netD, X_p, X_f, sigma, self.batch_size)
        return self._select_change_points(scores)

    def _select_change_points(self, scores: np.ndarray) -> np.ndarray:
        """Peaks of the score, by decreasing height, ``min_distance`` apart."""
        empty = np.empty(0, dtype=np.int64)
        if self.n_cps == 0:
            return empty
        valid = np.flatnonzero(~np.isnan(scores))
        if valid.size == 0:
            return empty
        start = int(valid[0])
        curve = scores[start : int(valid[-1]) + 1]
        distance = self.window_size if self.min_distance is None else self.min_distance
        peaks, props = find_peaks(curve, distance=distance, height=-np.inf)
        heights = props["peak_heights"]
        if self.n_cps is None:
            median = np.median(curve)
            scale = 1.4826 * np.median(np.abs(curve - median))
            if not scale > 0:
                return empty
            keep = heights > median + self.threshold * scale
        else:
            keep = np.zeros(peaks.size, dtype=bool)
            keep[np.argsort(-heights, kind="stable")[: self.n_cps]] = True
        return np.sort(peaks[keep] + start).astype(np.int64)
