# SPDX-License-Identifier: AGPL-3.0-only AND BSD-3-Clause
"""ClaSS: streaming time series segmentation with the classification score."""

from __future__ import annotations

import numpy as np

from ..base_online import BaseOnlineSegmenter, make_events
from ..param_schema import Closed, Interval, ParamDef, StrOptions

__all__ = ["ClaSSDetector"]


class ClaSSDetector(BaseOnlineSegmenter):
    """Classification Score Stream (ClaSS), an online change point detector.

    ClaSS keeps the last ``sliding_window_size`` points of a univariate stream
    and maintains, point by point, the k nearest neighbours of every
    subsequence of width ``window_size`` in that window. Every ``jump`` points,
    it scores each split of the window after the last reported change point
    with a self-supervised k-NN classifier (the ClaSP profile, cross-validated
    with a macro F1 score) and reports the best split as a change point when a
    rank-sum test on the predicted labels is significant. Each change point is
    reported once, with its position and its detection time.

    The subsequence width is learned with SuSS on the first ``n_warmup``
    points (the warm-up); the stream is then processed from its first point.

    Parameters
    ----------
    sliding_window_size : int, default=10_000
        Number of most recent points kept in the sliding window (``d`` in the
        paper; ``n_timepoints`` in claspy). The paper's default.
    n_warmup : int or None, default=1_000
        Number of initial points on which ``window_size`` is learned. The
        stream emits nothing before the warm-up is complete. ``None`` uses
        ``sliding_window_size``, as the paper (Algorithm 1, line 3) and
        claspy do: 10,000 points with the defaults, longer than many
        streams (the change points the warm-up holds are reported when it
        completes). The default of 1,000 points, a few periods of most
        signals, lets the stream emit early; larger values are capped at
        ``sliding_window_size``.
    window_size : {"suss", "fft", "acf"} or int, default="suss"
        Subsequence width, or the method that learns it on the warm-up.
    k_neighbours : int, default=3
        Number of nearest neighbours of each subsequence.
    distance : str, default="znormed_euclidean_distance"
        Subsequence distance: ``"znormed_euclidean_distance"`` (Pearson
        correlation, the paper's default), ``"euclidean_distance"`` or
        ``"cinvariant_euclidean_distance"``.
    jump : int, default=5
        A split is searched every ``jump`` points.
    validation : {"significance_test", "score_threshold"}, default="significance_test"
        Test that accepts a candidate split.
    threshold : float or str, default="default"
        p-value threshold of the significance test (``"default"`` = 1e-50, the
        paper's choice) or score threshold (``"default"`` = 0.75).
    excl_radius : int, default=5
        Exclusion radius of the ClaSS profile, in multiples of ``window_size``;
        it must exceed ``k_neighbours``. The minimum segment length of the
        stream stays ``5 * window_size``, as in claspy.
    axis : int, default=0
        Time axis of the input.

    Attributes
    ----------
    window_size_ : int or np.ndarray
        Subsequence width in use, once the warm-up is complete (one per
        channel on a multivariate stream).

    Notes
    -----
    This detector wraps the streaming segmentation of claspy 0.2.8
    (BSD-3-Clause, Copyright (c) 2023, Arik Ermshaus), vendored in this
    subpackage with the batch ClaSP code of :mod:`tsseg.algorithms.clap`,
    with the split rule of the authors' code (below); see the subpackage
    ``README.md`` for the changes.

    Events and replay:

    - :meth:`update` ingests points and returns the change points detected
      meanwhile; a change point found while the warm-up buffer is replayed is
      emitted when the warm-up completes. Scores are ``NaN`` (claspy does not
      log them).
    - :meth:`predict` replays a whole series. When the series is shorter than
      the warm-up, the warm-up ends with the series: ``window_size`` is learned
      on all its points, which are then segmented, as in the authors'
      evaluation (``n_warmup=None``: a warm-up of ``min(10_000, n)``
      points). A stream fed by
      :meth:`update` emits nothing before its warm-up completes.

    The split follows the authors' code rather than claspy: the change point
    is the profile argmax plus ``window_size``, it is rejected when it lies
    within ``5 * window_size`` of the window edge, and the next segment
    starts at the reported change point (claspy applies the offset to the
    reported position only, so it accepted changes that had just entered the
    window, placed early).

    Differences from the paper: the significance test uses all the
    cross-validated labels of the window, where the paper resamples 1,000 of
    them with replacement (Section 3.3; inherited from claspy); splits are
    searched every ``jump`` points and at least ``5 * window_size`` from the
    window edges (as in the authors' code). The profile always uses the macro
    F1 score (claspy's ``score="accuracy"`` has no effect, so it is not
    exposed).

    **Multivariate streams.** The paper evaluates univariate streams only.
    On a multivariate stream, each channel runs its own ClaSS (its own
    warm-up, subsequence width and sliding window), and their change points
    are merged into one stream of events, in order of detection time: a
    change point is emitted if it lies more than ``5 * window_size`` points
    (the minimum segment length of ClaSS, with the width of its channel)
    after the last one emitted, and is otherwise taken for a detection of
    that change by another channel. This is the ensembling of the batch
    detectors (``multivariate_strategy="ensembling"``), with the union of
    the channels and the minimum segment length as tolerance. A change seen
    by any channel is reported; false alarms add up over the channels.

    References
    ----------
    .. [1] Ermshaus, A., Schäfer, P., and Leser, U. Raising the ClaSS of
       Streaming Time Series Segmentation. PVLDB 17(8):1953-1966, 2024.
       https://doi.org/10.14778/3659437.3659450

    Examples
    --------
    >>> import numpy as np
    >>> from tsseg.algorithms import ClaSSDetector
    >>> rng = np.random.default_rng(0)
    >>> t = np.arange(3000)
    >>> X = np.where(t < 1500, np.sin(t / 5), np.sign(np.sin(t / 12)))
    >>> X = X + 0.1 * rng.standard_normal(t.size)
    >>> det = ClaSSDetector(sliding_window_size=2000)
    >>> events = np.concatenate([det.update(X[i : i + 100]) for i in range(0, 3000, 100)])
    >>> events.dtype.names
    ('position', 'detection_time', 'score')
    """

    _tags = {
        "capability:univariate": True,
        "capability:multivariate": True,
        "online:memory": "window",
        "python_dependencies": ["numba"],
    }

    _parameter_schema = {
        "sliding_window_size": ParamDef(
            constraint=Interval(int, 1, None, Closed.LEFT),
            description="Number of most recent points kept in the sliding window.",
        ),
        "n_warmup": ParamDef(
            constraint=Interval(int, 1, None, Closed.LEFT),
            nullable=True,
            description="Warm-up length (None = sliding_window_size).",
        ),
        "window_size": ParamDef(
            constraint=[
                StrOptions({"suss", "fft", "acf"}),
                Interval(int, 1, None, Closed.LEFT),
            ],
            description="Subsequence width or the method that learns it.",
        ),
        "k_neighbours": ParamDef(
            constraint=Interval(int, 1, None, Closed.LEFT),
            description="Number of nearest neighbours.",
        ),
        "distance": ParamDef(
            constraint=StrOptions(
                {
                    "znormed_euclidean_distance",
                    "euclidean_distance",
                    "cinvariant_euclidean_distance",
                }
            ),
            description="Subsequence distance.",
        ),
        "jump": ParamDef(
            constraint=Interval(int, 1, None, Closed.LEFT),
            description="A split is searched every jump points.",
        ),
        "validation": ParamDef(
            constraint=StrOptions({"significance_test", "score_threshold"}),
            description="Test that accepts a candidate split.",
        ),
        "threshold": ParamDef(
            constraint=[
                StrOptions({"default"}),
                Interval(float, 0, 1, Closed.BOTH),
            ],
            description="p-value or score threshold ('default' = paper's).",
        ),
        "excl_radius": ParamDef(
            constraint=Interval(int, 1, None, Closed.LEFT),
            description="Exclusion radius of the profile, in multiples of window_size.",
        ),
    }

    _stream_attributes = ("_engine", "_channels", "_last_cp")

    def __init__(
        self,
        *,
        sliding_window_size: int = 10_000,
        n_warmup: int | None = 1_000,
        window_size: str | int = "suss",
        k_neighbours: int = 3,
        distance: str = "znormed_euclidean_distance",
        jump: int = 5,
        validation: str = "significance_test",
        threshold: str | float = "default",
        excl_radius: int = 5,
        axis: int = 0,
    ) -> None:
        self.sliding_window_size = sliding_window_size
        self.n_warmup = n_warmup
        self.window_size = window_size
        self.k_neighbours = k_neighbours
        self.distance = distance
        self.jump = jump
        self.validation = validation
        self.threshold = threshold
        self.excl_radius = excl_radius
        super().__init__(axis=axis)

    # Stream -----------------------------------------------------------

    def _make_engine(self, n_warmup: int):
        from .streaming_segmentation import StreamingClaSPSegmentation

        return StreamingClaSPSegmentation(
            n_timepoints=self.sliding_window_size,
            n_warmup=n_warmup,
            window_size=self.window_size,
            k_neighbours=self.k_neighbours,
            distance=self.distance,
            jump=self.jump,
            validation=self.validation,
            threshold=self.threshold,
            log_cps=True,
            excl_radius=self.excl_radius,
        )

    def _init_stream(self) -> None:
        if self.excl_radius <= self.k_neighbours:
            # claspy would raise this at the first scoring, mid-stream
            raise ValueError(
                f"excl_radius ({self.excl_radius}) must be larger than "
                f"k_neighbours ({self.k_neighbours})"
            )
        if self.n_channels_ > 1:
            # One univariate ClaSS per channel; see _merge.
            params = self.get_params()
            self._channels = [type(self)(**params) for _ in range(self.n_channels_)]
            self._last_cp = None
            return
        n_warmup = self.sliding_window_size if self.n_warmup is None else self.n_warmup
        self._engine = self._make_engine(n_warmup)

    def _feed(self, engine, x: np.ndarray, start: int, detection_time=None):
        """Feed ``x`` point by point; return the change points emitted."""
        positions, times = [], []
        logged = len(engine.change_points)
        for i, value in enumerate(x):
            engine.update(value)
            if len(engine.change_points) > logged:
                new = engine.change_points[logged:]
                logged = len(engine.change_points)
                positions.extend(int(cp) for cp in new)
                t = start + i if detection_time is None else detection_time
                times.extend([t] * len(new))
        return make_events(positions, times)

    def _merge(self, per_channel: list[np.ndarray]) -> np.ndarray:
        """Change points of the channels, as one stream of events.

        Events are taken in order of detection time (then position, then
        channel); one is emitted if it starts more than ``5 * window_size``
        points (the minimum segment length of ClaSS, with the subsequence
        width of its channel) after the last change point emitted, and
        dropped otherwise, as a detection of that change by another channel.
        """
        found = [
            (int(e["detection_time"]), int(e["position"]), c)
            for c, events in enumerate(per_channel)
            for e in events
        ]
        positions, times = [], []
        for detection_time, position, c in sorted(found):
            gap = 5 * int(self._channels[c].window_size_)
            if self._last_cp is None or position > self._last_cp + gap:
                positions.append(position)
                times.append(detection_time)
                self._last_cp = position
        return make_events(positions, times)

    def _update(self, X: np.ndarray) -> np.ndarray:
        if self.n_channels_ > 1:
            return self._merge(
                [
                    det.update(X[:, c : c + 1], axis=0)
                    for c, det in enumerate(self._channels)
                ]
            )
        x = np.ascontiguousarray(X[:, 0], dtype=np.float64)
        return self._feed(self._engine, x, start=self.n_seen_)

    def _finish_stream(self) -> np.ndarray:
        if self.n_channels_ > 1:
            return self._merge([det._finish_stream() for det in self._channels])
        engine = self._engine
        n_buffered = engine.warmup_counter
        if n_buffered == 0 or n_buffered >= engine.n_warmup:
            return make_events([], [])
        # The series ended during the warm-up: learn the subsequence width on
        # the points seen, then segment them (authors' evaluation protocol).
        buffered = engine.warmup[-n_buffered:].copy()
        self._engine = engine = self._make_engine(n_buffered)
        return self._feed(engine, buffered, start=0, detection_time=self.n_seen_ - 1)

    @property
    def window_size_(self) -> int | np.ndarray:
        channels = self.__dict__.get("_channels")
        if self.__dict__.get("_engine") is None and channels is not None:
            return np.array([det.window_size_ for det in channels])
        engine = self.__dict__.get("_engine")
        if engine is None or engine.warmup_counter < engine.n_warmup:
            raise AttributeError("window_size_ is set once the warm-up is complete")
        return int(engine.window_size)

    @classmethod
    def _get_test_params(cls, parameter_set: str = "default"):
        """Parameters for the generic tests: a warm-up short enough to emit."""
        return {"sliding_window_size": 1000, "n_warmup": 200}
