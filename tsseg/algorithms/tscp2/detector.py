"""TensorFlow reimplementation of the TS-CP2 contrastive change point detector."""

from __future__ import annotations

import random
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from .._random import numpy_state
from ..base import BaseSegmenter
from ..param_schema import (
    Closed,
    DataDependent,
    HasType,
    Interval,
    ParamDef,
    StrOptions,
)

try:  # pragma: no cover - optional dependency guidance
    import tensorflow as _tf
except ImportError:  # pragma: no cover - allow module import without TensorFlow
    _tf = None

if TYPE_CHECKING:  # pragma: no cover - link real types for static analysis
    import tensorflow as tf
else:
    tf = _tf

from . import losses
from .network import TemporalEncoder

_DEFAULT_DILATIONS = (1, 2, 4, 8)


def _int_tuple(values, default):
    """``values`` as a tuple of ints, or ``default`` when it is ``None``."""
    return default if values is None else tuple(int(v) for v in values)


__all__ = ["TSCP2Detector"]


LossFn = Callable[..., tuple[Any, Any, Any]]


_LOSS_REGISTRY: dict[str, LossFn] = {
    "nce": losses.info_nce_loss,
    "info_nce": losses.info_nce_loss,
    "dcl": losses.debiased_contrastive_loss,
    "fc": losses.focal_contrastive_loss,
    "harddcl": losses.hard_contrastive_loss,
}

_SIMILARITY_REGISTRY: dict[str, Callable[[Any, Any], Any]] = {
    "cosine": losses.cosine_similarity_dim2,
    "dot": losses.dot_similarity_dim2,
    "euclidean": losses.euclidean_similarity_dim2,
    "edit": losses.edit_similarity_dim2,
}

_SIMILARITY_DIAG_REGISTRY: dict[str, Callable[[Any, Any], Any]] = {
    "cosine": losses.cosine_similarity_dim1,
    "dot": losses.dot_similarity_dim1,
    "euclidean": losses.euclidean_similarity_dim1,
    "edit": losses.edit_similarity_dim1,
}


@dataclass
class _TrainingStats:
    pos_sim: float
    neg_sim: float


def _spaced_peaks(
    centers: np.ndarray,
    scores: np.ndarray,
    min_distance: int,
    n_peaks: int | None = None,
) -> np.ndarray:
    """Return the highest-scoring centres, at least ``min_distance`` apart.

    A change point raises the change score of every window pair centred less
    than one window from it, so neighbouring centres share its peak. The
    centres are visited by decreasing score (the earliest first on a tie);
    one closer than ``min_distance`` to a centre already kept is skipped.

    Parameters
    ----------
    centers : np.ndarray
        Candidate centres, increasing.
    scores : np.ndarray
        Change score of each candidate.
    min_distance : int
        Minimal distance between two kept centres.
    n_peaks : int, optional
        Number of centres to return: the visit stops once that many are kept
        and, when fewer are, the highest-scoring skipped centres complete the
        set. ``None`` keeps every centre that is not skipped.

    Returns
    -------
    np.ndarray
        The kept centres, increasing.
    """
    order = np.argsort(-scores, kind="stable")
    blocked = np.zeros(centers.shape[0], dtype=bool)
    kept: list[int] = []
    for i in order:
        if n_peaks is not None and len(kept) == n_peaks:
            break
        if blocked[i]:
            continue
        kept.append(i)
        lo = np.searchsorted(centers, centers[i] - min_distance, side="right")
        hi = np.searchsorted(centers, centers[i] + min_distance, side="left")
        blocked[lo:hi] = True
    if n_peaks is not None and len(kept) < n_peaks:
        taken = set(kept)
        rest = [i for i in order if i not in taken]
        kept.extend(rest[: n_peaks - len(kept)])
    return np.sort(centers[np.asarray(kept, dtype=int)])


class TSCP2Detector(BaseSegmenter):
    """Time Series Change Point Detection with contrastive predictive coding.

    This implementation mirrors the original TensorFlow TS-CP2 reference
    (Deldari et al., WWW'21, https://doi.org/10.1145/3442381.3449903).

    Each window pair (history, future) of ``2 * window_size`` points is
    encoded by a temporal convolutional network (TCN); the change score at the
    centre of the pair is one minus the similarity of the two codes.

    Parameters
    ----------
    window_size : int, default=128
        Length of the history and of the future window. ``fit`` needs at
        least ``2 * window_size`` points. A series of exactly that many points
        holds a single window pair: ``fit`` then trains on windows of
        ``window_size // 2`` points, with a ``UserWarning``; ``window_size``
        itself is left unchanged. ``predict`` uses the window of ``fit`` and
        needs at least twice as many points, unless ``refit_on_predict`` is
        set (the window is then halved as often as the series requires).
    n_cps : int, optional
        Number of change points: the centres of the window pairs with the
        highest change score, at least one window apart (see Notes); when the
        series is too short for ``n_cps`` such centres, the highest-scoring
        closer ones complete the set. Takes precedence over
        ``similarity_threshold``. ``0`` returns no change point (the encoder is
        still trained by ``fit``).
    similarity_threshold : float, optional
        The pair centres whose similarity is below this value are the
        candidate change points; of those less than one window apart, only the
        highest-scoring one is kept (see Notes). With neither ``n_cps`` nor
        ``similarity_threshold``, ``fit`` learns the threshold from the last
        training batch, ``pos - (pos - neg) / 3``, with ``pos`` and ``neg`` the
        mean similarities of positive and negative pairs, and stores it in
        ``threshold_``: the parameter stays ``None``, so the next ``fit`` (or a
        clone) learns its own.
    stride : int, default=5
        Step between consecutive window pairs, hence between candidate change
        points.
    code_size : int, default=32
        Dimension of the learned representation.
    nb_filters : int, default=64
        Number of filters of the TCN.
    kernel_size : int, default=4
        Kernel size of the TCN.
    dilations : sequence of int, default=(1, 2, 4, 8)
        Dilation factors of the TCN layers; ``None`` means ``(1, 2, 4, 8)``.
    nb_stacks : int, default=2
        Number of stacks of residual blocks of the TCN.
    dropout_rate : float, default=0.0
        Dropout rate of the TCN.
    dense_units : sequence of int, optional
        Units of the ReLU dense layers between the TCN and the final linear
        projection to ``code_size``. ``None`` means ``(2 * (w // 2), w // 2)``,
        with ``w`` the window trained on (``window_size`` but on a short
        series).
    batch_size : int, default=64
        Training batch size; the last incomplete batch is dropped when there
        are at least ``batch_size`` window pairs.
    epochs : int, default=100
        Number of training epochs.
    learning_rate : float, default=1e-3
        Learning rate of the Adam optimiser.
    loss : str, default="nce"
        Contrastive loss: ``"nce"`` or its alias ``"info_nce"`` (InfoNCE),
        ``"dcl"`` (debiased), ``"fc"`` (focal, which drops the hardest
        negatives) or ``"harddcl"`` (hard negatives).
    temperature : float, default=0.1
        Temperature of the contrastive loss.
    tau : float, default=0.1
        Class prior ``tau_plus`` of the ``"dcl"`` and ``"harddcl"`` losses.
    beta : float, default=0.1
        Weight of the reweighting of the negatives by their similarity in the
        ``"harddcl"`` loss (``0``: no reweighting); for ``"fc"``, the fraction
        of the hardest negatives that is dropped (clipped to [0, 0.5]).
    similarity : str, default="cosine"
        Similarity of two codes, used by the loss and by the change score:
        ``"cosine"``, ``"dot"``, ``"euclidean"`` or ``"edit"``.
    refit_on_predict : bool, default=False
        Retrain the encoder on ``X`` when ``predict`` receives a series other
        than the one seen by ``fit``.
    random_state : int or None, default=None
        Seed of the encoder's weight initialisation, the shuffling of the
        training windows and the dropout masks. ``None`` gives a different
        model at each fit. An integer makes ``fit`` reproducible on a given
        machine and TensorFlow build: every fit (including the refit done by
        ``refit_on_predict``) calls ``tf.keras.utils.set_random_seed``. The
        global Python and NumPy generators are then put back as they were;
        TensorFlow's stays reseeded, as its state cannot be read.
    axis : int, default=0
        The time axis of ``X``: ``0`` if time points are rows.

    Attributes
    ----------
    threshold_ : float or None
        Similarity threshold used by ``predict``: ``similarity_threshold`` when
        given, else the one learned by ``fit``; ``None`` when ``n_cps`` is set.

    Notes
    -----
    A change point at ``t`` lies inside both windows of every pair centred
    less than one window from ``t``: the change score rises over that whole
    neighbourhood, not at ``t`` alone. One change point is kept per peak: the
    candidates are visited by decreasing change score, and one less than one
    window from a change point already kept is skipped. The paper looks for
    the peaks of the dissimilarity, and the reference code counts each run of
    consecutive pairs below the threshold as one detection. The window is
    ``window_size``, or the shorter window that ``fit`` trains on when the
    series is short.
    """

    _tags = {
        "capability:univariate": True,
        "capability:multivariate": True,
        "fit_is_empty": False,
        "returns_dense": True,
        "detector_type": "change_point_detection",
        "python_dependencies": ["tensorflow", "tcn"],
        "capability:unsupervised": True,
        "capability:semi_supervised": True,
    }

    _parameter_schema = {
        "window_size": ParamDef(
            constraint=Interval(int, 1, None, Closed.LEFT),
            description="Sliding window size for building pairs.",
            group="windowing",
        ),
        "n_cps": ParamDef(
            constraint=Interval(int, 0, None, Closed.LEFT),
            description="Number of change points (None = auto-threshold).",
            nullable=True,
            group="stopping_criterion",
        ),
        "similarity_threshold": ParamDef(
            constraint=Interval(float, 0, 1, Closed.BOTH),
            description="Similarity threshold for detecting change points.",
            nullable=True,
            group="stopping_criterion",
        ),
        "stride": ParamDef(
            constraint=Interval(int, 1, None, Closed.LEFT),
            description="Step between successive window pairs.",
            group="windowing",
        ),
        "code_size": ParamDef(
            constraint=Interval(int, 1, None, Closed.LEFT),
            description="Dimension of the learned representation.",
            group="architecture",
        ),
        "nb_filters": ParamDef(
            constraint=Interval(int, 1, None, Closed.LEFT),
            description="Number of TCN filters.",
            group="architecture",
        ),
        "kernel_size": ParamDef(
            constraint=Interval(int, 1, None, Closed.LEFT),
            description="TCN kernel size.",
            group="architecture",
        ),
        "nb_stacks": ParamDef(
            constraint=Interval(int, 1, None, Closed.LEFT),
            description="Number of TCN stacks.",
            group="architecture",
        ),
        "dropout_rate": ParamDef(
            constraint=Interval(float, 0, 1, Closed.BOTH),
            description="Dropout rate.",
            group="architecture",
        ),
        "dense_units": ParamDef(
            constraint=HasType((tuple, list, np.ndarray)),
            description="Units for optional dense layers after TCN.",
            nullable=True,
            ui_hidden=True,
            group="architecture",
        ),
        "batch_size": ParamDef(
            constraint=Interval(int, 1, None, Closed.LEFT),
            description="Training batch size.",
            group="training",
        ),
        "epochs": ParamDef(
            constraint=Interval(int, 1, None, Closed.LEFT),
            description="Number of training epochs.",
            group="training",
        ),
        "learning_rate": ParamDef(
            constraint=Interval(float, 0, None, Closed.NEITHER),
            description="Optimiser learning rate.",
            group="training",
        ),
        "loss": ParamDef(
            constraint=StrOptions({"nce", "info_nce", "dcl", "fc", "harddcl"}),
            description="Contrastive loss function.",
            group="contrastive",
        ),
        "temperature": ParamDef(
            constraint=Interval(float, 0, None, Closed.NEITHER),
            description="Temperature for the contrastive loss.",
            group="contrastive",
        ),
        "tau": ParamDef(
            constraint=Interval(float, 0, None, Closed.NEITHER),
            description="Tau parameter (debiased / focal losses).",
            group="contrastive",
        ),
        "beta": ParamDef(
            constraint=Interval(float, 0, None, Closed.NEITHER),
            description="Beta parameter (hard contrastive loss).",
            group="contrastive",
        ),
        "similarity": ParamDef(
            constraint=StrOptions({"cosine", "dot", "euclidean", "edit"}),
            description="Similarity function.",
            group="contrastive",
        ),
        "refit_on_predict": ParamDef(
            constraint=HasType((bool,)),
            description="Re-train the encoder on the prediction data.",
        ),
        "random_state": ParamDef(
            constraint=Interval(int, 0, None, Closed.LEFT),
            description="Random seed (weights, shuffling, dropout).",
            nullable=True,
            group="training",
        ),
        "_cross_constraints": [
            DataDependent(
                "window_size * 2 <= n_samples",
                "Series must have at least 2 * window_size samples",
            ),
        ],
    }

    def __init__(
        self,
        *,
        window_size: int = 128,
        n_cps: int | None = None,
        similarity_threshold: float | None = None,
        stride: int = 5,
        code_size: int = 32,
        nb_filters: int = 64,
        kernel_size: int = 4,
        dilations: tuple[int, ...] | None = (1, 2, 4, 8),
        nb_stacks: int = 2,
        dropout_rate: float = 0.0,
        dense_units: tuple[int, ...] | None = None,
        batch_size: int = 64,
        epochs: int = 100,
        learning_rate: float = 1e-3,
        loss: str = "nce",
        temperature: float = 0.1,
        tau: float = 0.1,
        beta: float = 0.1,
        similarity: str = "cosine",
        refit_on_predict: bool = False,
        random_state: int | None = None,
        axis: int = 0,
    ) -> None:
        if n_cps is not None and similarity_threshold is not None:
            similarity_threshold = None
        if loss not in _LOSS_REGISTRY:
            raise ValueError(
                f"Unknown loss '{loss}'. Choose from {sorted(_LOSS_REGISTRY)}"
            )
        if similarity not in _SIMILARITY_REGISTRY:
            raise ValueError(
                f"Unknown similarity '{similarity}'. Choose from {sorted(_SIMILARITY_REGISTRY)}"
            )
        self.loss = loss
        self.similarity = similarity
        self.window_size = int(window_size)
        self.n_cps = None if n_cps is None else int(n_cps)
        self.similarity_threshold = (
            None if similarity_threshold is None else float(similarity_threshold)
        )
        self.stride = max(int(stride), 1)
        self.code_size = int(code_size)
        # Checked here, converted when the encoder is built: the parameters
        # are stored as given, which scikit-learn's clone requires.
        _int_tuple(dilations, _DEFAULT_DILATIONS)
        _int_tuple(dense_units, None)
        self.dilations = dilations
        self.nb_filters = int(nb_filters)
        self.kernel_size = int(kernel_size)
        self.nb_stacks = int(nb_stacks)
        self.dropout_rate = float(dropout_rate)
        self.dense_units = dense_units
        self.batch_size = int(batch_size)
        self.epochs = int(epochs)
        self.learning_rate = float(learning_rate)
        self.loss_name = loss
        self.temperature = float(temperature)
        self.tau = float(tau)
        self.beta = float(beta)
        self.similarity_name = similarity
        self.refit_on_predict = refit_on_predict
        self.random_state = random_state
        self._encoder: TemporalEncoder | None = None
        self._train_stats: _TrainingStats | None = None
        self._train_signal: np.ndarray | None = None
        # Window of the fitted encoder: ``window_size``, or less on a short series.
        self._window_size: int | None = None
        self._loss_fn: LossFn = _LOSS_REGISTRY[self.loss_name]
        self._similarity_matrix_fn = _SIMILARITY_REGISTRY[self.similarity_name]
        self._similarity_diag_fn = _SIMILARITY_DIAG_REGISTRY[self.similarity_name]
        super().__init__(axis=axis)

    def _ensure_2d(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            return X[:, np.newaxis]
        if X.ndim != 2:
            raise ValueError("TSCP2Detector expects 1D or 2D arrays")
        return X

    def _fit_window_size(self, n_samples: int) -> int:
        """Return the window to train on: ``window_size``, halved while too long.

        A series of at most ``2 * window`` points holds a single window pair,
        too few to contrast. ``window_size`` is a hyper-parameter and is left
        unchanged.
        """
        window = self.window_size
        while n_samples <= 2 * window:
            if window <= 1:
                raise ValueError(
                    f"Input series (length={n_samples}) is too short for analysis. "
                    "Cannot reduce window_size further."
                )
            warnings.warn(
                f"Input series ({n_samples} points) is not longer than two "
                f"windows of {window} points: training on windows of "
                f"{window // 2} points (window_size={self.window_size} is "
                "left unchanged).",
                UserWarning,
                stacklevel=3,
            )
            window //= 2
        return window

    def _build_pairs(
        self, signal: np.ndarray, window: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_samples, _ = signal.shape
        total = n_samples - 2 * window
        histories: list[np.ndarray] = []
        futures: list[np.ndarray] = []
        centers: list[int] = []
        for start in range(0, total + 1, self.stride):
            hist = signal[start : start + window]
            fut = signal[start + window : start + 2 * window]
            histories.append(hist)
            futures.append(fut)
            centers.append(start + window)
        history_arr = np.stack(histories)
        future_arr = np.stack(futures)
        center_arr = np.asarray(centers, dtype=int)
        return history_arr, future_arr, center_arr

    def _make_dataset(self, history: np.ndarray, future: np.ndarray) -> tf.data.Dataset:
        drop_last = history.shape[0] >= self.batch_size
        dataset = tf.data.Dataset.from_tensor_slices(
            (
                tf.convert_to_tensor(history.astype(np.float32)),
                tf.convert_to_tensor(future.astype(np.float32)),
            )
        )
        buffer = max(history.shape[0], self.batch_size * 4)
        dataset = dataset.shuffle(buffer_size=buffer, reshuffle_each_iteration=True)
        dataset = dataset.batch(self.batch_size, drop_remainder=drop_last)
        return dataset

    def _loss_kwargs(self) -> dict[str, float]:
        params: dict[str, float] = {"temperature": self.temperature}
        if self.loss_name in {"dcl", "harddcl"}:
            params["tau_plus"] = self.tau
        if self.loss_name == "fc":
            params["elimination_topk"] = self.beta
        if self.loss_name == "harddcl":
            params["beta"] = self.beta
        return params

    def _new_encoder(self, n_features, window):
        return TemporalEncoder(
            input_features=n_features,
            window_size=window,
            code_size=self.code_size,
            nb_filters=self.nb_filters,
            kernel_size=self.kernel_size,
            dilations=_int_tuple(self.dilations, _DEFAULT_DILATIONS),
            nb_stacks=self.nb_stacks,
            dropout_rate=self.dropout_rate,
            dense_units=_int_tuple(self.dense_units, None),
        )

    def __getstate__(self):
        """Keep trained weights and threshold without serializing a Keras model."""
        state = self.__dict__.copy()
        encoder = state.pop("_encoder", None)
        if encoder is not None:
            state["_serialized_encoder_weights"] = encoder.get_weights()
        return state

    def __setstate__(self, state):
        weights = state.pop("_serialized_encoder_weights", None)
        self.__dict__.update(state)
        if weights is not None:
            builder = type(self)(**self._encoder_parameters)
            self._encoder = builder._new_encoder(
                self._train_signal.shape[1], self._window_size
            )
            self._encoder.set_weights(weights)

    def _fit(self, X, y=None):  # noqa: D401 - docstring inherited
        if self.random_state is None:
            return self._train(X)
        # Keras 3 initialisers draw their seeds from Python's ``random``:
        # ``tf.random.set_seed`` alone leaves the weights unseeded.
        caller = random.getstate()
        with numpy_state(self.random_state):
            try:
                tf.keras.utils.set_random_seed(self.random_state)
                return self._train(X)
            finally:
                random.setstate(caller)

    def _train(self, X):
        """Train the encoder on ``X`` with the current global generators."""
        # An in-place edit of the caller's buffer is a new prediction series.
        signal = self._ensure_2d(X).copy()
        window = self._fit_window_size(signal.shape[0])
        history, future, _ = self._build_pairs(signal, window)
        if history.shape[0] < 2:
            raise ValueError("Not enough windowed samples for contrastive training")
        n_features = signal.shape[1]
        self._encoder_parameters = self.get_params(deep=False).copy()
        encoder = self._new_encoder(n_features, window)
        optimiser = tf.keras.optimizers.Adam(self.learning_rate)
        dataset = self._make_dataset(history, future)
        loss_kwargs = self._loss_kwargs()
        last_pos, last_neg = 0.0, 0.0

        # Adam creates its slots here: a compiled step cannot create variables.
        optimiser.build(encoder.trainable_variables)

        @tf.function(reduce_retracing=True)
        def train_step(hist_batch, fut_batch):
            with tf.GradientTape() as tape:
                z_hist = encoder(hist_batch, training=True)
                z_fut = encoder(fut_batch, training=True)
                z_hist = tf.math.l2_normalize(z_hist, axis=1)
                z_fut = tf.math.l2_normalize(z_fut, axis=1)
                loss, pos_sim, neg_sim = self._loss_fn(
                    z_hist,
                    z_fut,
                    self._similarity_matrix_fn,
                    **loss_kwargs,
                )
            grads = tape.gradient(loss, encoder.trainable_variables)
            optimiser.apply_gradients(
                zip(grads, encoder.trainable_variables, strict=False)
            )
            return pos_sim, neg_sim

        for _ in range(self.epochs):
            for hist_batch, fut_batch in dataset:
                last_pos, last_neg = train_step(hist_batch, fut_batch)
        last_pos, last_neg = float(last_pos), float(last_neg)

        self._encoder = encoder
        self._window_size = window
        self._train_stats = _TrainingStats(pos_sim=last_pos, neg_sim=last_neg)
        self._train_signal = signal
        if self.n_cps is not None:
            self.threshold_ = None
        elif self.similarity_threshold is not None:
            self.threshold_ = self.similarity_threshold
        else:
            self.threshold_ = last_pos - (last_pos - last_neg) / 3.0
        return self

    def _predict(self, X):  # noqa: D401 - docstring inherited
        if self._encoder is None:
            raise RuntimeError("TSCP2Detector must be fitted before predict")
        signal = self._ensure_2d(X)
        if (
            self._train_signal is not None
            and signal.shape[1] != self._train_signal.shape[1]
        ):
            raise ValueError("Input feature dimension differs from the fitted data")
        if self.refit_on_predict and (
            self._train_signal is None or not np.array_equal(signal, self._train_signal)
        ):
            self._fit(signal)
            signal = self._train_signal
        window = self._window_size
        if signal.shape[0] < 2 * window:
            raise ValueError(
                f"TSCP2Detector.predict needs at least {2 * window} points (two "
                f"windows of {window} points, as in fit), got {signal.shape[0]}. "
                "Set refit_on_predict=True to train on this series instead."
            )
        history, future, centers = self._build_pairs(signal, window)
        history_tensor = tf.convert_to_tensor(history.astype(np.float32))
        future_tensor = tf.convert_to_tensor(future.astype(np.float32))
        z_hist = self._encoder(history_tensor, training=False)
        z_fut = self._encoder(future_tensor, training=False)
        similarities = self._similarity_diag_fn(z_hist, z_fut).numpy()
        change_scores = 1.0 - similarities
        # Pairs centred less than one window from a change point all see it:
        # keep one centre per peak of the change score.
        if self.n_cps is not None:
            if self.n_cps == 0:
                return np.array([], dtype=int)
            bkps = _spaced_peaks(centers, change_scores, window, n_peaks=self.n_cps)
        else:
            mask = similarities < self.threshold_
            bkps = _spaced_peaks(centers[mask], change_scores[mask], window)
        bkps = np.unique(bkps.astype(int))
        bkps = bkps[(bkps > 0) & (bkps < signal.shape[0])]
        return bkps
