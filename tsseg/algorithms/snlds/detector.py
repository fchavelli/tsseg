# SPDX-License-Identifier: AGPL-3.0-only
"""SNLDS (Switching Non-Linear Dynamical System) detector for time series segmentation.

Wraps the CAVI-SNLDS model from:
    Dong, Z., Seybold, B., Murphy, K., & Bui, H. (2020).
    Collapsed Amortized Variational Inference for Switching Nonlinear Dynamical Systems.
    ICML 2020.

The model learns discrete regime labels via variational inference with a
forward-backward algorithm over discrete states, making it a natural state
detector.
"""

from __future__ import annotations

import logging
import random
from typing import Any

import numpy as np

from ..base import BaseSegmenter
from ..param_schema import Closed, Interval, ParamDef, StrOptions

logger = logging.getLogger(__name__)


class SNLDSDetector(BaseSegmenter):
    """State detector based on Switching Non-Linear Dynamical Systems (CAVI-SNLDS).

    Uses collapsed amortized variational inference to learn discrete regimes
    in time series data.  After training, the discrete state posterior
    ``p(s_t | x_{1:T}, z_{1:T})`` is used to assign a regime label to each
    time-step.

    .. warning::
        **Experimental.** A historical TSB-SEG pilot, before the numerical
        corrections to the objectives and covariances, scored below a random
        segmentation and switched labels far too often. Benchmark quality of
        the corrected model has not been established. See the documentation page.

    Parameters
    ----------
    n_states : int, default=3
        Number of discrete regimes (K).
    hidden_dim : int, default=8
        Dimension of the continuous latent state z_t.
    rnn_dim : int, default=4
        Hidden dimension of the posterior inference RNN.
    rnn_type : str, default="simplernn"
        RNN cell type for inference network ("gru", "lstm", "simplernn").
    n_train_steps : int, default=2000
        Number of gradient steps for training.
    learning_rate : float, default=1e-3
        Learning rate for Adam optimiser.
    batch_size : int, default=8
        Number of training windows per gradient step.
    train_window : int or None, default=256
        Length of the training windows, drawn at random positions of the series
        at each step. ``None`` (or a value at least the length of the series)
        trains on the whole series, with ``batch_size`` copies of it.
    objective : str, default="elbo"
        Training objective ("elbo" or "iwae").
    use_temperature_annealing : bool, default=False
        Anneal the temperature of the discrete transitions from
        ``temperature_init`` down to 1 (see Notes).
    temperature_init : float, default=1000.0
        Initial temperature.
    use_cross_entropy_reg : bool, default=False
        Add the cross-entropy regulariser on regime usage, with a weight that
        decays from ``xent_init`` towards 0 (see Notes).
    xent_init : float, default=1000.0
        Initial weight of the cross-entropy regulariser.
    random_state : int or None, default=42
        Seed of the training windows, of the initial weights, and of
        TensorFlow (global seed, set at the start of ``fit`` and ``predict``),
        which seeds the posterior samples. With an integer, fit and predict
        are reproducible (see Notes); ``None`` draws new windows and weights
        at every fit.
    verbose : int, default=0
        Log the objective ten times during training when ``>= 1``.
    axis : int, default=0
        Time axis of the input array.

    Notes
    -----
    By default, training uses neither the temperature annealing nor the
    cross-entropy regulariser, at a learning rate of 1e-3, as in the paper's
    bouncing ball experiment (appendix), where they are not needed. Compressed
    into a few thousand steps, the schedules keep the learned transitions
    close to uniform, or even favour switching, so that the labels change
    hundreds of times.

    When switched on, the schedules follow the paper's Reacher experiment,
    scaled to ``n_train_steps``: there, the regulariser weight starts at 1,000
    and decays by a factor 0.975 every 500 steps after step 50,000, the
    temperature does the same after step 100,000 (down to 1), and training
    lasts 300,000 steps. Here the weight decays after ``n_train_steps / 6``
    steps and the temperature after ``n_train_steps / 3``, by 0.975 every
    ``n_train_steps / 600`` steps, so that both reach the same final values.

    Training on random windows bounds the cost of a step, which otherwise
    runs a forward-backward pass over the whole series. The paper trains on
    minibatches of 32 short sequences (50 to 100 steps) from many trajectories;
    here the windows come from the single series to segment. Prediction uses
    the whole series.

    Two fits with the same ``random_state`` start from the same weights, draw
    the same windows and the same posterior samples, so they give the same
    model, and two calls to ``predict`` on one fitted model give the same
    labels. The inference network samples the continuous states inside a
    TensorFlow while loop that runs several steps in parallel; each step draws
    its noise with a stateless seed derived from the step index, so the order
    in which the steps run does not change the draws. This holds for one
    machine and one TensorFlow build (checked on CPU). The outcome still
    depends strongly on the seed: on a series of three segments with clear
    mean shifts (1,000 points), seeds 0 to 4 gave adjusted Rand indices of
    0.03 to 0.57 (measured before the sampling was made reproducible).

    The vendored model code comes from Google Research (Apache License 2.0),
    see ``tsseg/algorithms/snlds/vendor``.

    References
    ----------
    .. [1] Dong, Z., Seybold, B., Murphy, K., & Bui, H. (2020). Collapsed
       Amortized Variational Inference for Switching Nonlinear Dynamical
       Systems. ICML.
    """

    _tags: dict[str, Any] = {
        "X_inner_type": "np.ndarray",
        "fit_is_empty": False,
        "returns_dense": False,
        "capability:univariate": True,
        "capability:multivariate": True,
        "detector_type": "state_detection",
        # n_states is the number of regimes of the model, not an upper bound (the
        # optional cross-entropy regulariser pushes the posterior to use all of
        # them).
        "capability:unsupervised": False,
        "capability:semi_supervised": True,
        "python_dependencies": ["tensorflow", "tensorflow_probability", "tf_keras"],
        # set to True by __init__ when random_state is None
        "non_deterministic": False,
    }

    _parameter_schema = {
        "n_states": ParamDef(
            constraint=Interval(int, 1, None, Closed.LEFT),
            description="Number of discrete regimes.",
        ),
        "hidden_dim": ParamDef(
            constraint=Interval(int, 1, None, Closed.LEFT),
            description="Dimension of the continuous latent state.",
            group="architecture",
        ),
        "rnn_dim": ParamDef(
            constraint=Interval(int, 1, None, Closed.LEFT),
            description="Hidden size of the inference RNN.",
            group="architecture",
        ),
        "rnn_type": ParamDef(
            constraint=StrOptions({"gru", "lstm", "simplernn"}),
            description="Inference RNN cell.",
            group="architecture",
        ),
        "n_train_steps": ParamDef(
            constraint=Interval(int, 1, None, Closed.LEFT),
            description="Number of gradient steps.",
            group="training",
        ),
        "learning_rate": ParamDef(
            constraint=Interval(float, 0, None, Closed.NEITHER),
            description="Adam learning rate.",
            group="training",
        ),
        "batch_size": ParamDef(
            constraint=Interval(int, 1, None, Closed.LEFT),
            description="Training windows per gradient step.",
            group="training",
        ),
        "train_window": ParamDef(
            constraint=Interval(int, 2, None, Closed.LEFT),
            nullable=True,
            description="Length of the training windows (None: whole series).",
            group="training",
        ),
        "objective": ParamDef(
            constraint=StrOptions({"elbo", "iwae"}),
            description="Training objective.",
            group="training",
        ),
        "temperature_init": ParamDef(
            constraint=Interval(float, 1, None, Closed.LEFT),
            description="Initial temperature of the discrete transitions.",
            group="training",
        ),
        "xent_init": ParamDef(
            constraint=Interval(float, 0, None, Closed.LEFT),
            description="Initial weight of the cross-entropy regulariser.",
            group="training",
        ),
    }

    def __init__(
        self,
        *,
        n_states: int = 3,
        hidden_dim: int = 8,
        rnn_dim: int = 4,
        rnn_type: str = "simplernn",
        n_train_steps: int = 2000,
        learning_rate: float = 1e-3,
        batch_size: int = 8,
        train_window: int | None = 256,
        objective: str = "elbo",
        use_temperature_annealing: bool = False,
        temperature_init: float = 1000.0,
        use_cross_entropy_reg: bool = False,
        xent_init: float = 1000.0,
        random_state: int | None = 42,
        verbose: int = 0,
        axis: int = 0,
    ):
        self.n_states = n_states
        self.hidden_dim = hidden_dim
        self.rnn_dim = rnn_dim
        self.rnn_type = rnn_type
        self.n_train_steps = n_train_steps
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.train_window = train_window
        self.objective = objective
        self.use_temperature_annealing = use_temperature_annealing
        self.temperature_init = temperature_init
        self.use_cross_entropy_reg = use_cross_entropy_reg
        self.xent_init = xent_init
        self.random_state = random_state
        self.verbose = verbose
        super().__init__(axis=axis)
        if random_state is None:
            self.set_tags(non_deterministic=True)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def __getstate__(self):
        """Store trained weights without Keras subclass-config serialization."""
        state = self.__dict__.copy()
        model = state.pop("_model", None)
        if model is not None:
            state["_serialized_model_weights"] = model.get_weights()
        return state

    def __setstate__(self, state):
        weights = state.pop("_serialized_model_weights", None)
        self.__dict__.update(state)
        if weights is not None:
            import tensorflow as tf

            builder = type(self)(**self._model_parameters)
            self._model = builder._build_model(self._obs_dim, self._model_window)
            self._model(
                tf.zeros((1, self._model_window, self._obs_dim)),
                temperature=1.0,
                num_samples=1,
            )
            self._model.set_weights(weights)

    def _build_model(self, obs_dim: int, num_steps: int):
        """Construct the SNLDS model, with initial weights set by ``random_state``.

        Keras 3 draws the seed of an initializer created without one from
        Python's ``random`` module, which ``tf.random.set_seed`` does not
        seed: two fits with the same ``random_state`` started from different
        weights. The module is seeded while the layers are created, then given
        its state back, so the caller's ``random`` stream is left as it was.
        """
        if self.random_state is None:
            return self._construct_model(obs_dim, num_steps)
        state = random.getstate()
        random.seed(self.random_state)
        try:
            return self._construct_model(obs_dim, num_steps)
        finally:
            random.setstate(state)

    def _construct_model(self, obs_dim: int, num_steps: int):
        """Construct the SNLDS model and training utilities."""
        import tensorflow as tf

        from .vendor import config_utils, model_cavi_snlds, utils

        if self.random_state is not None:
            tf.random.set_seed(self.random_state)

        K = self.n_states
        H = self.hidden_dim

        # --- Emission p(x_t | z_t) ---
        config_emission = config_utils.get_distribution_config(
            triangular_cov=False,
            trainable_cov=False,
        )
        emission_network = utils.build_dense_network(
            [max(8, H), 32, obs_dim],
            ["relu", "relu", None],
        )

        # --- Inference q(z_t | x_{1:T}) ---
        config_inference = config_utils.get_distribution_config(triangular_cov=True)
        posterior_rnn = utils.build_rnn_cell(
            rnn_type=self.rnn_type,
            rnn_hidden_dim=self.rnn_dim,
        )
        posterior_mlp = utils.build_dense_network(
            [32, H],
            ["relu", None],
        )

        # --- Initial distribution p(z_0) ---
        config_z_initial = config_utils.get_distribution_config(triangular_cov=True)

        # --- Continuous transition p(z_t | z_{t-1}, s_t) ---
        config_z_transition = config_utils.get_distribution_config(
            triangular_cov=True,
            trainable_cov=True,
            sigma_scale=0.1,
            raw_sigma_bias=1e-5,
            sigma_min=1e-5,
        )
        z_transition_networks = [
            utils.build_dense_network([256, H], ["relu", None]) for _ in range(K)
        ]

        # --- Discrete transition p(s_t | s_{t-1}, x_{t-1}) ---
        num_categ_sq = K * K
        network_s_transition = utils.build_dense_network(
            [4 * num_categ_sq, num_categ_sq],
            ["relu", None],
        )

        model = model_cavi_snlds.create_model(
            num_categ=K,
            hidden_dim=H,
            observation_dim=obs_dim,
            config_emission=config_emission,
            config_inference=config_inference,
            config_z_initial=config_z_initial,
            config_z_transition=config_z_transition,
            network_emission=emission_network,
            network_input_embedding=lambda x: x,
            network_posterior_mlp=posterior_mlp,
            network_posterior_rnn=posterior_rnn,
            network_s_transition=network_s_transition,
            networks_z_transition=z_transition_networks,
            name="snlds",
        )
        model.build(input_shape=(self.batch_size, num_steps, obs_dim))
        return model

    def _get_schedules(self):
        """Temperature and cross-entropy weight as functions of the step.

        The paper's Reacher schedule (300,000 steps) scaled to ``n_train_steps``,
        see the class Notes.
        """
        from .vendor import config_utils, utils

        n = self.n_train_steps
        decay_steps = max(1.0, n / 600.0)

        temp_config = config_utils.get_temperature_config(
            decay_rate=0.975,
            decay_steps=decay_steps,
            initial_temperature=float(self.temperature_init),
            minimal_temperature=1.0,
            kickin_steps=n / 3.0,
            use_temperature_annealing=self.use_temperature_annealing,
        )
        xent_config = config_utils.get_cross_entropy_config(
            decay_rate=0.975,
            decay_steps=decay_steps,
            initial_value=float(self.xent_init),
            kickin_steps=n / 6.0,
            use_entropy_annealing=self.use_cross_entropy_reg,
        )

        def get_temperature(step):
            if temp_config.use_temperature_annealing:
                return utils.schedule_exponential_decay(
                    step, temp_config, temp_config.minimal_temperature
                )
            return 1.0

        def get_xent_coef(step):
            if xent_config.use_entropy_annealing:
                return utils.schedule_exponential_decay(step, xent_config)
            return 0.0

        return get_temperature, get_xent_coef

    # ------------------------------------------------------------------
    # BaseSegmenter interface
    # ------------------------------------------------------------------

    def _fit(self, X: np.ndarray, y=None):
        """Train the SNLDS model on the input time series.

        Parameters
        ----------
        X : np.ndarray, shape (n_timepoints, n_channels)
        """
        import tensorflow as tf

        if self.random_state is not None:
            tf.random.set_seed(self.random_state)
        rng = np.random.default_rng(self.random_state)

        n_timepoints, obs_dim = X.shape
        self._obs_dim = obs_dim

        # Normalise input
        self._mean = X.mean(axis=0)
        self._std = X.std(axis=0) + 1e-8
        X_norm = ((X - self._mean) / self._std).astype(np.float32)

        # Training windows: random positions, fixed length
        window = n_timepoints
        if self.train_window is not None:
            window = min(int(self.train_window), n_timepoints)
        n_starts = n_timepoints - window + 1

        def next_batch():
            starts = rng.integers(0, n_starts, size=self.batch_size)
            return tf.constant(np.stack([X_norm[i : i + window] for i in starts]))

        # Build model
        self._model_parameters = self.get_params(deep=False).copy()
        self._model_window = window
        self._model = self._build_model(obs_dim, window)
        optimizer = tf.keras.optimizers.Adam()

        get_temperature, get_xent_coef = self._get_schedules()

        # Compiled training step for performance
        objective_key = self.objective

        @tf.function
        def _train_step(data, temperature, xent_coef):
            with tf.GradientTape() as tape:
                result = self._model(data, temperature, num_samples=1)
                log_likelihood = result[objective_key]
                cross_entropy = result["cross_entropy"]
                loss = -1.0 * (log_likelihood + xent_coef * cross_entropy)

            grads = tape.gradient(loss, self._model.trainable_variables)
            clipped_grads = [
                tf.clip_by_value(g, -5.0, 5.0) if g is not None else g for g in grads
            ]
            grads_and_vars = [
                (g, v)
                for g, v in zip(
                    clipped_grads, self._model.trainable_variables, strict=True
                )
                if g is not None
            ]
            optimizer.apply_gradients(grads_and_vars)
            return log_likelihood, cross_entropy

        # Training loop
        for step in range(self.n_train_steps):
            temperature = get_temperature(step)
            xent_coef = get_xent_coef(step)
            optimizer.learning_rate = self.learning_rate

            log_likelihood, _ = _train_step(
                next_batch(),
                tf.constant(temperature, dtype=tf.float32),
                tf.constant(xent_coef, dtype=tf.float32),
            )

            if self.verbose >= 1 and (step % max(1, self.n_train_steps // 10)) == 0:
                ll_val = tf.reduce_mean(log_likelihood).numpy()
                logger.info(
                    "SNLDS step %d/%d — %s: %.4f",
                    step,
                    self.n_train_steps,
                    self.objective,
                    ll_val,
                )

        return self

    def _predict(self, X: np.ndarray) -> np.ndarray:
        """Predict discrete state labels for each time step.

        Parameters
        ----------
        X : np.ndarray, shape (n_timepoints, n_channels)
            The number of channels must match the series given to ``fit``.

        Returns
        -------
        labels : np.ndarray, shape (n_timepoints,)
            Integer state labels in {0, ..., n_states-1}.
        """
        import tensorflow as tf

        if X.shape[1] != self._obs_dim:
            raise ValueError(
                f"X has {X.shape[1]} channels, but SNLDSDetector was fitted on "
                f"{self._obs_dim}"
            )

        # Normalise with training stats
        X_norm = (X - self._mean) / self._std
        X_tensor = tf.constant(X_norm[np.newaxis, :, :], dtype=tf.float32)

        # The model samples z from its posterior: seed it for reproducibility
        if self.random_state is not None:
            tf.random.set_seed(self.random_state)

        # Run model at temperature=1.0 (no annealing at inference), compiled: the
        # forward-backward pass over a long series is very slow in eager mode
        @tf.function(autograph=False)
        def _infer(data):
            return self._model(data, temperature=1.0, num_samples=1)["posterior_llk"]

        # posterior_llk: [1, T, K] — log p(s_t = k | x, z)
        log_posterior = _infer(X_tensor)
        labels = tf.argmax(log_posterior, axis=-1).numpy()[0]  # [T]

        return labels.astype(np.int64)
