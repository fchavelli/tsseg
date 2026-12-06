from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.signal import find_peaks

from tsseg.algorithms._constructor import _deprecate_positional_args

from ..base import BaseSegmenter
from ..param_schema import (
    Closed,
    DataDependent,
    DependsOn,
    Interval,
    ParamDef,
    StrOptions,
)
from . import utils


@dataclass
class _TireConfig:
    window_size: int
    stride: int
    domain: Literal["TD", "FD", "both"]
    intermediate_dim_td: int
    latent_dim_td: int
    nr_shared_td: int
    nr_ae_td: int
    loss_weight_td: float
    intermediate_dim_fd: int
    latent_dim_fd: int
    nr_shared_fd: int
    nr_ae_fd: int
    loss_weight_fd: float
    nfft: int
    norm_mode: Literal["window", "timeseries"]
    peak_distance_fraction: float
    max_epochs: int
    patience: int
    learning_rate: float


class TireDetector(BaseSegmenter):
    """TIRE (Time-Invariant Representation) change point detector.

    Each channel is first rescaled to [-1, 1] on the whole series given to
    ``predict`` (a constant channel is set to 0). Autoencoders learn the
    representation of sliding windows in the time domain and, from the
    modulus of the discrete Fourier transform of the window of each channel,
    in the frequency domain; their shared features are smoothed by a
    triangular moving average. The change score of every time step is the
    prominence of the dissimilarity between consecutive learned
    representations, relative to the highest one.
    With ``n_segments`` the ``n_segments - 1`` most prominent peaks are
    returned; otherwise every peak whose relative prominence reaches
    ``prominence_threshold``. Two returned peaks are at least
    ``peak_distance_fraction`` of the series length apart (0: no constraint).

    Parameters
    ----------
    window_size : int, default=20
        Length of the sliding windows (at least 4, below the series length);
        also the target time scale for comparison and for the half-width of
        the triangular representation and dissimilarity filters.
    stride : int, default=1
        Step between consecutive windows, at most ``window_size``. The
        comparison lag and both filter half-widths are
        ``ceil(window_size / stride)`` window rows. Compared windows are
        adjacent when stride divides window_size; otherwise their gap is
        smaller than one stride. Scores are placed midway between the end
        of the first window and the start of the second, retaining fractional
        centers for interpolation onto time point indices.
    domain : {"TD", "FD", "both"}, default="both"
        Representations learned in the time domain (``"TD"``), the frequency
        domain (``"FD"``) or both, concatenated with weights that equalise
        the 95th percentiles of their dissimilarities. Only the autoencoders
        of the chosen domain are trained: the ``*_td`` parameters are unused
        with ``"FD"``, the ``*_fd`` ones, ``nfft`` and ``norm_mode`` with
        ``"TD"``.
    intermediate_dim_td : int, default=0
        Width of the hidden layer of each time domain autoencoder; ``0``
        means no hidden layer.
    latent_dim_td : int, default=1
        Dimension of the latent code of each time domain autoencoder.
    nr_shared_td : int, default=1
        Number of latent dimensions that are shared, that is, kept close for
        consecutive windows; at most ``latent_dim_td``. Only they form the
        representation.
    nr_ae_td : int, default=3
        Number of consecutive windows encoded in parallel, with the same
        weights, by the time domain autoencoder.
    loss_weight_td : float, default=1.0
        Weight of the term that keeps the shared codes of consecutive windows
        close, added to the reconstruction error.
    intermediate_dim_fd : int, default=10
        As ``intermediate_dim_td``, for the frequency domain autoencoders.
    latent_dim_fd : int, default=1
        As ``latent_dim_td``, for the frequency domain.
    nr_shared_fd : int, default=1
        As ``nr_shared_td``, for the frequency domain.
    nr_ae_fd : int, default=3
        As ``nr_ae_td``, for the frequency domain.
    loss_weight_fd : float, default=1.0
        As ``loss_weight_td``, for the frequency domain.
    nfft : int, default=30
        Number of points of the discrete Fourier transform of the window of
        each channel, whose ``nfft // 2 + 1`` first bins are kept (``nfft //
        2`` with ``norm_mode="window"``, which drops bin 0) and rescaled to
        [-1, 1] channel by channel. A window longer than ``nfft`` is cut to
        its first ``nfft`` points.
    norm_mode : {"window", "timeseries"}, default="timeseries"
        Mean removed before the Fourier transform, channel by channel: that
        of each window, or that of the whole series.
    peak_distance_fraction : float, default=0.0
        Minimum distance between two returned peaks, as a fraction of the
        series length (``0``: no constraint).
    max_epochs : int, default=20
        Maximum number of training epochs of each autoencoder.
    patience : int, default=5
        Training stops after ``patience`` epochs in which the loss does not
        decrease by more than 1e-6; the weights of the best epoch are kept.
    learning_rate : float, default=1e-3
        Learning rate of the Adam optimiser.
    n_segments : int, optional
        Number of segments: the ``n_segments - 1`` most prominent peaks are
        returned (none when ``n_segments=1``). ``None`` selects the peaks by
        ``prominence_threshold``.
    prominence_threshold : float, default=0.5
        Minimum prominence of a returned peak, relative to the highest one,
        when ``n_segments`` is ``None``.
    axis : int, default=0
        The time axis of ``X``: ``0`` if time points are rows.
    random_state : int, optional
        Seed of torch's global random generator (weights, batch shuffling),
        set when the detector is built and at each ``fit``; ``None`` sets 0.

    Notes
    -----
    ``fit`` only stores the series: the autoencoders are trained on ``X`` by
    ``predict``. ``change_scores_`` holds the change score of each time point
    after ``predict``. A constant series (every channel constant) gives zero
    scores and no change point, even with ``n_segments``.

    The rescaling (§III-B of the paper), the Fourier transform of each channel
    (eq. 3) and the smoothing of the representations in every domain (eq. 11)
    follow the paper. The original code transforms the concatenated windows of
    the channels, cut to ``nfft`` points, and leaves the rescaling to the
    caller.
    """

    _tags = {
        "capability:univariate": True,
        "capability:multivariate": True,
        "returns_dense": True,
        "fit_is_empty": False,
        "python_dependencies": ["torch"],
        "detector_type": "change_point_detection",
        "capability:unsupervised": True,
        "capability:semi_supervised": True,
    }

    _parameter_schema = {
        "window_size": ParamDef(
            constraint=Interval(int, 4, None, Closed.LEFT),
            description="Sliding window size (>= 4).",
            group="windowing",
        ),
        "stride": ParamDef(
            constraint=Interval(int, 1, None, Closed.LEFT),
            description="Stride between consecutive windows.",
            group="windowing",
        ),
        "domain": ParamDef(
            constraint=StrOptions({"TD", "FD", "both"}),
            description="Domain(s) for representation learning.",
        ),
        "intermediate_dim_td": ParamDef(
            constraint=Interval(int, 0, None, Closed.LEFT),
            description="Hidden dim of TD autoencoder (0 = skip).",
            group="architecture_td",
        ),
        "latent_dim_td": ParamDef(
            constraint=Interval(int, 1, None, Closed.LEFT),
            description="Latent dim of TD autoencoder.",
            group="architecture_td",
        ),
        "nr_shared_td": ParamDef(
            constraint=Interval(int, 0, None, Closed.LEFT),
            description="Shared latent dims for TD.",
            group="architecture_td",
        ),
        "nr_ae_td": ParamDef(
            constraint=Interval(int, 1, None, Closed.LEFT),
            description="Number of parallel TD autoencoders.",
            group="architecture_td",
        ),
        "loss_weight_td": ParamDef(
            constraint=Interval(float, 0, None, Closed.LEFT),
            description="Loss weight for TD component.",
            group="architecture_td",
        ),
        "intermediate_dim_fd": ParamDef(
            constraint=Interval(int, 0, None, Closed.LEFT),
            description="Hidden dim of FD autoencoder (0 = skip).",
            group="architecture_fd",
        ),
        "latent_dim_fd": ParamDef(
            constraint=Interval(int, 1, None, Closed.LEFT),
            description="Latent dim of FD autoencoder.",
            group="architecture_fd",
        ),
        "nr_shared_fd": ParamDef(
            constraint=Interval(int, 0, None, Closed.LEFT),
            description="Shared latent dims for FD.",
            group="architecture_fd",
        ),
        "nr_ae_fd": ParamDef(
            constraint=Interval(int, 1, None, Closed.LEFT),
            description="Number of parallel FD autoencoders.",
            group="architecture_fd",
        ),
        "loss_weight_fd": ParamDef(
            constraint=Interval(float, 0, None, Closed.LEFT),
            description="Loss weight for FD component.",
            group="architecture_fd",
        ),
        "nfft": ParamDef(
            constraint=Interval(int, 1, None, Closed.LEFT),
            description="FFT size for frequency-domain windows.",
            group="architecture_fd",
        ),
        "norm_mode": ParamDef(
            constraint=StrOptions({"window", "timeseries"}),
            description="Normalization scope.",
        ),
        "peak_distance_fraction": ParamDef(
            constraint=Interval(float, 0, 1, Closed.LEFT),
            description="Min distance between peaks, as a fraction of the series length (0: none).",
        ),
        "prominence_threshold": ParamDef(
            constraint=Interval(float, 0, 1, Closed.BOTH),
            description="Min peak prominence (relative to the highest) when n_segments is None.",
        ),
        "max_epochs": ParamDef(
            constraint=Interval(int, 1, None, Closed.LEFT),
            description="Maximum training epochs.",
            group="training",
        ),
        "patience": ParamDef(
            constraint=Interval(int, 1, None, Closed.LEFT),
            description="Early-stopping patience (epochs).",
            group="training",
        ),
        "learning_rate": ParamDef(
            constraint=Interval(float, 0, None, Closed.NEITHER),
            description="Optimiser learning rate.",
            group="training",
        ),
        "n_segments": ParamDef(
            constraint=Interval(int, 1, None, Closed.LEFT),
            description="Number of segments (overrides peak detection).",
            nullable=True,
        ),
        "random_state": ParamDef(
            constraint=Interval(int, 0, None, Closed.LEFT),
            description="Random seed.",
            nullable=True,
        ),
        "_cross_constraints": [
            DependsOn(
                "stride <= window_size",
                "stride must be <= window_size",
            ),
            DependsOn(
                "nr_shared_td <= latent_dim_td",
                "nr_shared_td must be <= latent_dim_td",
            ),
            DependsOn(
                "nr_shared_fd <= latent_dim_fd",
                "nr_shared_fd must be <= latent_dim_fd",
            ),
            DataDependent(
                "window_size < n_samples",
                "window_size must be less than series length",
            ),
        ],
    }

    @_deprecate_positional_args(
        "window_size",
        "stride",
        "domain",
        "intermediate_dim_td",
        "latent_dim_td",
        "nr_shared_td",
        "nr_ae_td",
        "loss_weight_td",
        "intermediate_dim_fd",
        "latent_dim_fd",
        "nr_shared_fd",
        "nr_ae_fd",
        "loss_weight_fd",
        "nfft",
        "norm_mode",
        "peak_distance_fraction",
        "max_epochs",
        "patience",
        "learning_rate",
    )
    def __init__(
        self,
        *,
        window_size: int = 20,
        stride: int = 1,
        domain: Literal["TD", "FD", "both"] = "both",
        intermediate_dim_td: int = 0,
        latent_dim_td: int = 1,
        nr_shared_td: int = 1,
        nr_ae_td: int = 3,
        loss_weight_td: float = 1.0,
        intermediate_dim_fd: int = 10,
        latent_dim_fd: int = 1,
        nr_shared_fd: int = 1,
        nr_ae_fd: int = 3,
        loss_weight_fd: float = 1.0,
        nfft: int = 30,
        norm_mode: Literal["window", "timeseries"] = "timeseries",
        peak_distance_fraction: float = 0.0,
        max_epochs: int = 20,
        patience: int = 5,
        learning_rate: float = 0.001,
        n_segments: int | None = None,
        prominence_threshold: float = 0.5,
        random_state: int | None = None,
        axis: int = 0,
    ) -> None:
        if window_size < 4:
            raise ValueError("window_size must be at least 4")
        super().__init__(axis=axis)

        # expose init parameters for get_params compatibility
        self.window_size = window_size
        self.stride = stride
        self.domain = domain
        self.intermediate_dim_td = intermediate_dim_td
        self.latent_dim_td = latent_dim_td
        self.nr_shared_td = nr_shared_td
        self.nr_ae_td = nr_ae_td
        self.loss_weight_td = loss_weight_td
        self.intermediate_dim_fd = intermediate_dim_fd
        self.latent_dim_fd = latent_dim_fd
        self.nr_shared_fd = nr_shared_fd
        self.nr_ae_fd = nr_ae_fd
        self.loss_weight_fd = loss_weight_fd
        self.nfft = nfft
        self.norm_mode = norm_mode
        self.peak_distance_fraction = peak_distance_fraction
        self.max_epochs = max_epochs
        self.patience = patience
        self.learning_rate = learning_rate
        self.random_state = random_state
        self.n_segments = n_segments
        self.prominence_threshold = prominence_threshold

        self.config = _TireConfig(
            window_size=window_size,
            stride=stride,
            domain=domain,
            intermediate_dim_td=intermediate_dim_td,
            latent_dim_td=latent_dim_td,
            nr_shared_td=nr_shared_td,
            nr_ae_td=nr_ae_td,
            loss_weight_td=loss_weight_td,
            intermediate_dim_fd=intermediate_dim_fd,
            latent_dim_fd=latent_dim_fd,
            nr_shared_fd=nr_shared_fd,
            nr_ae_fd=nr_ae_fd,
            loss_weight_fd=loss_weight_fd,
            nfft=nfft,
            norm_mode=norm_mode,
            peak_distance_fraction=peak_distance_fraction,
            max_epochs=max_epochs,
            patience=patience,
            learning_rate=learning_rate,
        )
        self._rng = np.random.default_rng(random_state)
        import torch  # found by the dependency check of ``super().__init__``

        torch.manual_seed(random_state or 0)

    # ---------------------------- helper utilities ------------------------- #
    def _prepare_windows(self, X: np.ndarray) -> np.ndarray:
        window_size = self.config.window_size
        stride = self.config.stride
        if X.ndim == 1:
            return utils.ts_to_windows(X, 0, window_size, stride)

        windows_per_channel = [
            utils.ts_to_windows(X[:, i], 0, window_size, stride)
            for i in range(X.shape[1])
        ]
        stacked = np.stack(windows_per_channel)
        return utils.combine_ts(stacked)

    def _frequency_windows(self, windows_td: np.ndarray, n_channels: int) -> np.ndarray:
        """DFT modulus of the window of each channel, concatenated (paper eq. 3).

        ``windows_td`` holds the windows of the channels one after the other
        (``_prepare_windows``); each channel is transformed, cut to
        ``nfft // 2 + 1`` bins and rescaled on its own.
        """
        per_channel = windows_td.reshape(windows_td.shape[0], n_channels, -1)
        return np.concatenate(
            [
                utils.calc_fft(
                    per_channel[:, c, :],
                    nfft=self.config.nfft,
                    norm_mode=self.config.norm_mode,
                )
                for c in range(n_channels)
            ],
            axis=1,
        )

    @staticmethod
    def _prepare_input_paes(windows: np.ndarray, nr_ae: int) -> np.ndarray:
        nr_windows = windows.shape[0]
        sequences = []
        for i in range(nr_ae):
            sequences.append(windows[i : nr_windows - nr_ae + 1 + i])
        return np.transpose(np.array(sequences), (1, 0, 2))

    def _train_autoencoder(
        self,
        windows: np.ndarray,
        intermediate_dim: int,
        latent_dim: int,
        nr_shared: int,
        nr_ae: int,
        loss_weight: float,
    ) -> np.ndarray:
        if windows.shape[0] < nr_ae + 1:
            raise ValueError(
                "Not enough windows to train the parallel autoencoders. Try reducing nr_ae or window_size."
            )
        # Deferred: torch is optional (checked at construction).
        import torch
        from torch.utils.data import DataLoader, TensorDataset

        from ._model import _ParallelAutoEncoder

        device = torch.device("cpu")
        model = _ParallelAutoEncoder(
            window_size=windows.shape[-1],
            intermediate_dim=intermediate_dim,
            latent_dim=latent_dim,
            nr_ae=nr_ae,
            nr_shared=nr_shared,
        ).to(device)

        new_windows = self._prepare_input_paes(windows, nr_ae)
        tensor = torch.from_numpy(new_windows).float().to(device)
        dataset = TensorDataset(tensor)
        loader = DataLoader(dataset, batch_size=min(64, len(dataset)), shuffle=True)

        optimizer = torch.optim.Adam(model.parameters(), lr=self.config.learning_rate)
        best_loss = math.inf
        epochs_no_improve = 0

        for epoch in range(self.config.max_epochs):
            model.train()
            total_loss = 0.0
            for (batch,) in loader:
                optimizer.zero_grad()
                recon, z_shared, _ = model(batch)
                mse_loss = torch.mean((batch - recon) ** 2)
                if z_shared.shape[1] > 1:
                    diff = z_shared[:, 1:, :] - z_shared[:, :-1, :]
                    shared_loss = torch.mean(diff**2)
                else:
                    shared_loss = torch.tensor(0.0, device=device)
                loss = mse_loss + loss_weight * shared_loss
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * batch.size(0)

            epoch_loss = total_loss / len(dataset)
            if epoch_loss + 1e-6 < best_loss:
                best_loss = epoch_loss
                epochs_no_improve = 0
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= self.config.patience:
                    break

        if "best_state" in locals():
            model.load_state_dict(best_state)

        model.eval()
        with torch.no_grad():
            encoded = model.encode(tensor).cpu().numpy()

        # Reconstruct shared representations similar to original implementation
        nr_windows = windows.shape[0]
        head = encoded[:, 0, :nr_shared]
        tail = encoded[-nr_ae + 1 :, nr_ae - 1, :nr_shared]
        combined = np.concatenate((head, tail), axis=0)
        # Ensure combined length matches original windows count
        if combined.shape[0] > nr_windows:
            combined = combined[:nr_windows]
        elif combined.shape[0] < nr_windows:
            pad = np.repeat(combined[-1:, :], nr_windows - combined.shape[0], axis=0)
            combined = np.concatenate((combined, pad), axis=0)
        return combined

    def _compute_latent_features(
        self, X: np.ndarray
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Shared features of the domains in use, ``None`` for the other one.

        Only the autoencoders of ``domain`` are trained: with ``"FD"``, a time
        domain autoencoder would be discarded after drawing from the torch
        random stream before the frequency domain one is initialised.
        """
        windows_td = self._prepare_windows(X)

        features_td = None
        if self.config.domain in {"TD", "both"}:
            features_td = self._train_autoencoder(
                windows_td,
                self.config.intermediate_dim_td,
                self.config.latent_dim_td,
                self.config.nr_shared_td,
                self.config.nr_ae_td,
                self.config.loss_weight_td,
            )

        features_fd = None
        if self.config.domain in {"FD", "both"}:
            windows_fd = self._frequency_windows(windows_td, X.shape[1])
            features_fd = self._train_autoencoder(
                windows_fd,
                self.config.intermediate_dim_fd,
                self.config.latent_dim_fd,
                self.config.nr_shared_fd,
                self.config.nr_ae_fd,
                self.config.loss_weight_fd,
            )
        return features_td, features_fd

    def _run_pipeline(self, X: np.ndarray) -> np.ndarray:
        features_td, features_fd = self._compute_latent_features(X)
        window_size, stride = self.config.window_size, self.config.stride
        lag = (window_size + stride - 1) // stride
        n_timepoints = X.shape[0]
        active_features = features_fd if self.config.domain == "FD" else features_td
        if active_features.shape[0] <= lag:
            return np.zeros(n_timepoints)

        if self.config.domain == "TD":
            features = features_td
        elif self.config.domain == "FD":
            features = features_fd
        else:
            beta = np.quantile(utils.distance(features_td, lag), 0.95)
            alpha = np.quantile(utils.distance(features_fd, lag), 0.95)
            features = np.concatenate((features_td * alpha, features_fd * beta), axis=1)
        # Paper eq. 11 and the original code: the shared features are smoothed
        # in every domain; the dissimilarity is smoothed below (eq. 14).
        features = utils.matched_filter(features, lag)
        distances = utils.distance(features, lag)

        distances = utils.matched_filter(distances, lag)
        scores = utils.new_peak_prominences(distances)[0]
        scores = np.array(scores)
        if scores.size == 0:
            scores = np.zeros_like(distances)
        scores = scores / (np.max(scores) + 1e-8)
        if scores.size == 0:
            return np.zeros(n_timepoints)
        # Score i compares the windows starting at i * stride and
        # (i + lag) * stride. Keep the exact midpoint between the end of the
        # first and start of the second, including fractional time points.
        positions = np.arange(scores.size) * stride + (window_size + lag * stride) / 2
        return np.interp(
            np.arange(n_timepoints), positions, scores, left=0.0, right=0.0
        )

    def _fit(self, X, y=None):
        self._rng = np.random.default_rng(self.random_state)
        self._fit_data = np.asarray(X, dtype=float)
        return self

    @staticmethod
    def _rescale_channels(X: np.ndarray) -> np.ndarray:
        """Map each channel to [-1, 1] on the whole series (paper §III-B).

        A constant channel is set to 0.
        """
        low = X.min(axis=0)
        span = X.max(axis=0) - low
        varies = span > 0
        scaled = 2 * (X - low) / np.where(varies, span, 1.0) - 1
        return np.where(varies, scaled, 0.0)

    def _predict(self, X):
        import torch

        # Prediction retrains the autoencoders. Reapply the declared seed so
        # replay and restored estimators do not depend on unrelated RNG use.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.random_state or 0)
            return self._predict_seeded(X)

    def _predict_seeded(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X[:, np.newaxis]
        if not np.any(np.ptp(X, axis=0) > 0):
            # A constant series has nothing to detect, whatever ``n_segments``.
            self.change_scores_ = np.zeros(X.shape[0])
            return np.empty(0, dtype=int)
        X = self._rescale_channels(X)
        scores = self._run_pipeline(X)
        self.change_scores_ = scores
        distance = max(1, int(round(self.peak_distance_fraction * X.shape[0])))

        if self.n_segments == 1:
            return np.empty(0, dtype=int)
        if self.n_segments is None:
            peaks, _ = find_peaks(
                scores, distance=distance, prominence=self.prominence_threshold
            )
            return peaks.astype(int)

        peaks, properties = find_peaks(
            scores,
            distance=distance,
            prominence=0,  # request prominence computation so we can rank peaks
        )
        if peaks.size == 0:
            return peaks.astype(int)
        prominences = properties["prominences"]
        order = np.argsort(-prominences)
        top_k = peaks[order][: self.n_segments - 1]
        top_k = np.sort(top_k)
        return top_k.astype(int)

    @classmethod
    def _get_test_params(cls, parameter_set="default"):
        return {
            "window_size": 16,
            "stride": 4,
            "n_segments": 3,
            "max_epochs": 5,
            "patience": 2,
            "intermediate_dim_td": 8,
            "latent_dim_td": 2,
            "nr_shared_td": 1,
            "nr_ae_td": 2,
            "intermediate_dim_fd": 8,
            "latent_dim_fd": 2,
            "nr_shared_fd": 1,
            "nr_ae_fd": 2,
            "domain": "TD",
        }
