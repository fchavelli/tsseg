"""
This module provides a wrapper for the CLaP algorithm to integrate it
with the tsseg library's API.
"""

import warnings

import numpy as np

from tsseg.algorithms._constructor import _deprecate_positional_args

from ..base import BaseSegmenter
from ..param_schema import (
    Closed,
    DataDependent,
    HasType,
    Interval,
    ParamDef,
    StrOptions,
)


class ClapDetector(BaseSegmenter):
    """
    A wrapper for the CLaP (Classification Label Profile)
    algorithm for time series state detection, compatible with aeon.

    Parameters
    ----------
    window_size : str or int, default="suss"
        The window size or the method to determine it ('suss', 'fft', 'acf').
    classifier : str, default="rocket"
        The aeon time series classifier that is cross-validated on the
        segments: ``"rocket"`` (``RocketClassifier``), ``"mrhydra"``
        (``MultiRocketHydraClassifier``), ``"weasel"`` (``WEASEL_V2``),
        ``"quant"`` (``QUANTClassifier``), ``"rdst"`` (``RDSTClassifier``),
        ``"proximityforest"`` (``ProximityForest``), ``"freshprince"``
        (``FreshPRINCEClassifier``) or ``"inception"``
        (``IndividualInceptionClassifier``, which needs the aeon deep learning
        extras, ``pip install aeon[dl]``).
    merge_score : str, default="cgain"
        The score that decides whether two confused segment labels are merged:
        ``"cgain"`` (classification gain), ``"f1_score"`` (macro F1),
        ``"log_loss"``, ``"ami"`` (adjusted mutual information),
        ``"hamming_loss"`` or ``"roc_auc"``.
    n_splits : int, default=5
        Number of splits for cross-validation.
    n_jobs : int, default=1
        The number of jobs to run in parallel. -1 means using all processors.
    sample_size : int, default=1000
        The number of samples to use for training the classifier.
    random_state : int, default=42
        Seed of the classifiers of CLaP. ClaSP, which finds the change points
        when ``change_points`` is not given, does not use it: its ensemble
        draws with a fixed seed (2357, as in claspy).
    axis : int, default=0
        The axis of the time series data.
    n_change_points : int, optional
        The number of change points to find (guided mode). Takes precedence
        over ``n_segments``; ``0`` yields a single segment, hence one state.
    change_points : array-like of int, optional
        Known change points (exact mode). When given, ClaSP is not run and
        ``n_change_points`` and ``n_segments`` are ignored.
    n_segments : int, optional
        The number of segments to find (guided mode), passed to ClaSP.
    distance : str, default="znormed_euclidean_distance"
        The distance ClaSP uses to find the k nearest neighbours of each
        window: ``"znormed_euclidean_distance"``, ``"euclidean_distance"`` or
        ``"cinvariant_euclidean_distance"`` (complexity invariant). The
        z-normalised default compares the shapes of the windows, so it misses
        a change of level alone (a mean shift in noise); the other two see it.
    validation : str, default="significance_test"
        How ClaSP accepts a candidate change point when it learns their number
        (no ``n_change_points``, ``n_segments`` or ``change_points``):
        ``"significance_test"`` (statistical test on the score profile) or
        ``"score_threshold"`` (minimum score). Not used in the other modes.
    threshold : str or float, default="default"
        The threshold of the validation: a p-value for
        ``"significance_test"``, a minimum score for ``"score_threshold"``.
        ``"default"`` means ``1e-15`` (univariate) or ``1e-30``
        (multivariate) for the test, and ``0.75`` for the score.

    Notes
    -----
    CLaP labels the segments between change points. Three usage patterns are
    supported:

    * **Exact** – pass the known change points as ``change_points``; they are
      used as they are.
    * **Guided** – pass ``n_change_points`` (or ``n_segments``). The count is
      forwarded to ``BinaryClaSPSegmentation``, without its validation:
      ``n_change_points=k`` gives ``k`` change points, fewer only when the
      segments are too short to split further (each part must span at least
      five windows). claspy validates them in this mode too, so it may return
      fewer, or none.
    * **Fully unsupervised** – the default behaviour: ClaSP estimates the
      change points and their number, each change point passing its
      validation (``validation`` and ``threshold``, the significance test by
      default).

    CLaP may then give two segments the same state label, so the number of
    states can be lower than the number of segments.

    ``y`` is never used: :meth:`fit` ignores it.

    CLaP labels the series given to ``fit``: ``predict(X)`` returns those
    labels when ``X`` has the same values, and otherwise labels ``X`` with a
    new fit, with a warning, leaving the fitted attributes unchanged.

    Attributes
    ----------
    states_ : np.ndarray
            An array of state labels for each time point.
            Available only after calling the `fit` or `fit_predict` method.
    change_points_ : np.ndarray
            The change points used for fitting the model.
    """

    _tags = {
        "capability:unequal_length": False,
        "capability:univariate": True,
        "capability:multivariate": True,
        "detector_type": "state_detection",
        "python_dependencies": ["numba", "aeon"],
        "fit_is_empty": False,
        "returns_dense": False,
        "capability:unsupervised": True,
        "capability:semi_supervised": True,
    }

    _parameter_schema = {
        "window_size": ParamDef(
            constraint=[
                StrOptions({"suss", "fft", "acf"}),
                Interval(int, 4, None, Closed.LEFT),
            ],
            description="Window size or auto-detection method.",
        ),
        "classifier": ParamDef(
            constraint=StrOptions(
                {
                    "mrhydra",
                    "rocket",
                    "weasel",
                    "quant",
                    "rdst",
                    "proximityforest",
                    "freshprince",
                    "inception",
                }
            ),
            description="aeon classifier cross-validated on the segments.",
        ),
        "merge_score": ParamDef(
            constraint=StrOptions(
                {"cgain", "f1_score", "log_loss", "ami", "hamming_loss", "roc_auc"}
            ),
            description="Scoring function for segment merging.",
        ),
        "n_splits": ParamDef(
            constraint=Interval(int, 2, None, Closed.LEFT),
            description="Number of cross-validation splits.",
        ),
        "n_jobs": ParamDef(
            constraint=Interval(int, -1, None, Closed.LEFT),
            description="Number of parallel jobs (-1 = all CPUs).",
        ),
        "sample_size": ParamDef(
            constraint=Interval(int, 10, None, Closed.LEFT),
            description="Samples for classifier training.",
        ),
        "random_state": ParamDef(
            constraint=Interval(int, 0, None, Closed.LEFT),
            description="Random seed.",
            nullable=True,
        ),
        "n_change_points": ParamDef(
            constraint=Interval(int, 0, None, Closed.LEFT),
            description="Number of change points (overrides n_segments).",
            nullable=True,
        ),
        "n_segments": ParamDef(
            constraint=Interval(int, 1, None, Closed.LEFT),
            description="Number of segments to detect.",
            nullable=True,
        ),
        "change_points": ParamDef(
            constraint=HasType((list, tuple, np.ndarray)),
            description="Known change points (exact mode; ClaSP is not run).",
            nullable=True,
            ui_hidden=True,
        ),
        "distance": ParamDef(
            constraint=StrOptions(
                {
                    "znormed_euclidean_distance",
                    "euclidean_distance",
                    "cinvariant_euclidean_distance",
                }
            ),
            description="Distance of ClaSP's k-NN.",
        ),
        "validation": ParamDef(
            constraint=StrOptions({"significance_test", "score_threshold"}),
            description="Validation of ClaSP's change points when it learns "
            "their number.",
        ),
        "threshold": ParamDef(
            constraint=[
                StrOptions({"default"}),
                Interval(float, 0, 1, Closed.BOTH),
            ],
            description="Threshold for validation ('default' or float in [0,1]).",
        ),
        "_cross_constraints": [
            DataDependent(
                "window_size < n_samples or isinstance(window_size, str)",
                "Integer window_size must be < series length",
            ),
        ],
    }

    @_deprecate_positional_args(
        "window_size",
        "classifier",
        "merge_score",
        "n_splits",
        "n_jobs",
        "sample_size",
        "random_state",
        "axis",
        "n_change_points",
        "change_points",
        "n_segments",
        "distance",
    )
    def __init__(
        self,
        *,
        window_size="suss",
        classifier="rocket",
        merge_score="cgain",
        n_splits=5,
        n_jobs=1,
        sample_size=1000,
        random_state=42,
        n_change_points=None,
        change_points=None,
        n_segments=None,
        distance="znormed_euclidean_distance",
        validation="significance_test",
        threshold="default",
        axis: int = 0,
    ):
        self.window_size = window_size
        self.classifier = classifier
        self.merge_score = merge_score
        self.n_splits = n_splits
        self.n_jobs = n_jobs
        self.sample_size = sample_size
        self.random_state = random_state
        self.n_change_points = n_change_points
        self.change_points = change_points
        self.n_segments = n_segments
        self.distance = distance
        self.validation = validation
        self.threshold = threshold
        super().__init__(axis=axis)

    def _fit(self, X, y=None):
        """
        Fits the CLaP model to the provided time series data.

        The change points are ``change_points`` when given (exact mode);
        otherwise ``BinaryClaSPSegmentation`` finds them, guided by
        ``n_change_points`` or ``n_segments`` when either is set.

        Parameters
        ----------
        X : np.ndarray
            A 1D or 2D numpy array representing the time series.
        y : None
            Ignored.

        Returns
        -------
        self : ClapDetector
            The fitted instance of the detector.
        """
        # Deferred: numba and aeon are optional (checked at construction).
        from .clap import CLaP
        from .segmentation import BinaryClaSPSegmentation
        from .utils import create_state_labels

        # a copy: an array modified in place after fit is a new series
        self._X = X.copy()
        # Numba cannot lower half-precision arrays in the ClaSP kernels.
        if X.dtype.type is np.float16:
            X = X.astype(float)
        # Numba accepts only native byte order; retain the raw snapshot above.
        if not X.dtype.isnative:
            X = X.astype(X.dtype.newbyteorder("="))
        # ClaSP's compiled FFT path uses float64 intermediates.
        if X.dtype == np.float32:
            X = X.astype(np.float64)
        if np.issubdtype(X.dtype, np.integer):
            X = X.astype(float)
        self.ts_len_ = X.shape[0]

        self._clap = CLaP(
            window_size=self.window_size,
            classifier=self.classifier,
            merge_score=self.merge_score,
            n_splits=self.n_splits,
            n_jobs=self.n_jobs,
            sample_size=self.sample_size,
            random_state=self.random_state,
        )

        # Determine change points
        if self.change_points is not None:
            # Exact mode (via init). CLaP reads ``change_points.shape``.
            self.change_points_ = np.asarray(self.change_points, dtype=int)
        else:
            # Unsupervised or Guided Semi-Supervised
            target_n_segments = self.n_segments
            if self.n_change_points is not None:
                target_n_segments = int(self.n_change_points) + 1

            # Without a count, ClaSP learns it and validates each change point
            # (significance test by default); a given count is returned as it
            # is (claspy validates both).
            if target_n_segments is None:
                n_seg_arg, validation = "learn", self.validation
            else:
                n_seg_arg, validation = target_n_segments, None

            clasp = BinaryClaSPSegmentation(
                n_segments=n_seg_arg,
                n_jobs=self.n_jobs,
                window_size=self.window_size,
                distance=self.distance,
                validation=validation,
                threshold=self.threshold,
            )
            clasp.fit_predict(X)
            self.change_points_ = clasp.change_points

        self._clap.fit(X, change_points=self.change_points_)

        # All computation is done in fit, pre-calculating the states.
        labels = self._clap.get_segment_labels()
        cps = self._clap.get_change_points()

        self.states_ = create_state_labels(cps, labels, self.ts_len_)

        return self

    def _predict(self, X):
        """Return the state label of each time point of ``X``.

        Parameters
        ----------
        X : np.ndarray
            The time series. If its values differ from those given to ``fit``,
            it is labelled with a new fit, with a warning, and the fitted
            attributes are left unchanged.

        Returns
        -------
        np.ndarray
            State labels of ``X``, of shape ``(n_timepoints,)``.
        """
        self._check_is_fitted()
        if np.array_equal(X, self._X):
            return self.states_.copy()
        warnings.warn(
            "Input data X differs from that given to fit(): labelling X with a "
            "new fit, without updating the fitted attributes. To store them, "
            "use fit(X) or fit_predict(X).",
            UserWarning,
            stacklevel=3,
        )
        # X is already time-major, whatever self.axis
        return self.clone().fit(X, axis=0).states_
