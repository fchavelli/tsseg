# SPDX-License-Identifier: AGPL-3.0-only
"""FLOSS (Fast Low-cost Online Semantic Segmentation) online detector."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from ..base_online import BaseOnlineSegmenter, make_events
from ..param_schema import Closed, HasType, Interval, ParamDef

__all__ = ["FLOSSDetector"]


@lru_cache(maxsize=16)
def _iac_1d(width: int) -> np.ndarray:
    """One-directional idealized arc curve of ``width`` subsequences.

    ``stumpy.floss`` fits it once per stream (a beta curve fitted to the arc
    curve of random forward links, 1,000 fits, numpy seed 0). It depends on
    the width only, so it is cached; the global numpy random state, which
    stumpy reseeds, is restored.
    """
    from stumpy.floss import _iac  # optional: checked at construction

    state = np.random.get_state()
    try:
        iac = _iac(width, bidirectional=False)
    finally:
        np.random.set_state(state)
    # stumpy.floss._cac replaces zeros in place on every call: do it once.
    iac[iac == 0.0] = 10**-10
    return iac


class FLOSSDetector(BaseOnlineSegmenter):
    """FLOSS, the online counterpart of FLUSS.

    FLOSS [1]_ keeps the last ``sliding_window_size`` points of a stream and,
    point by point, the right nearest neighbour of every subsequence of length
    ``window_size`` in that window (the one-directional matrix profile). Each
    neighbour link is an arc pointing forward in time; few arcs cross a
    regime change. The one-directional corrected arc curve (CAC\\ :sub:`1D`)
    divides the number of arcs crossing each point by the number expected
    without any regime structure (a beta curve, the IAC\\ :sub:`1D`), clipped
    to 1. Its first and last ``exclusion_factor * window_size`` values are set
    to 1. A change point is reported where the curve drops below
    ``threshold``.

    Parameters
    ----------
    window_size : int, default=10
        Subsequence length ``L``, about one period of the data (the paper's
        only parameter); also the unit of the exclusion zones. Default of
        :class:`~tsseg.algorithms.FLUSSDetector`.
    sliding_window_size : int, default=10_000
        Number of most recent points kept in the sliding window. The stream
        emits nothing before it is full. Default of the streaming evaluation
        of FLOSS in [3]_ (the paper's example keeps 20 seconds at 100 Hz,
        2,000 points, with ``window_size=65``).
    threshold : float, default=0.45
        A change point is reported where the corrected arc curve is below
        ``threshold``. The paper learns it per domain (mean minus three
        standard deviations of the curve minimum on data without regime
        change; 0.089 on arterial blood pressure). Default: the value of the
        FLOSS wrapper of [3]_, chosen by mean rank on its training series.
    exclusion_factor : int, default=5
        Exclusion zones, in multiples of ``window_size``: two change points
        are at least ``exclusion_factor * window_size`` points apart (the
        paper's 5), and the curve is set to 1 on this many subsequence
        lengths at both ends of the window (``stumpy.floss`` uses the same
        factor; the paper sets one length ``L`` at each end).
    normalize : bool, default=True
        ``True``: z-normalized Euclidean distances between subsequences (the
        matrix profile's default); ``False``: raw Euclidean distances. Passed
        to ``stumpy``.
    axis : int, default=0
        Time axis of the input.

    Attributes
    ----------
    profile_ : np.ndarray
        Corrected arc curve of the current sliding window, after the last
        point ingested by :meth:`update` (mean over the channels; ends set to
        1, see Notes): ``sliding_window_size - window_size + 1`` values, where
        ``profile_[i]`` is the curve at the subsequence that starts at point
        ``n_seen_ - sliding_window_size + i``. This is the curve the regime
        extraction reads, before it excludes the points near the last change
        point. Read-only snapshot: later points do not modify it. Set once
        the window is full (``AttributeError`` before), discarded by
        :meth:`reset_stream` and :meth:`fit`; :meth:`predict` does not change
        it.

    Notes
    -----
    The matrix profile, its update and the corrected arc curve come from
    ``stumpy.floss`` (BSD-3-Clause), one stream per channel. Multivariate
    series use the mean of the curves of the channels (the multivariate
    framework of [2]_, Section 3.4, as
    ``FLUSSDetector(multivariate_strategy="cac_mean")``). A change seen by a
    few channels is diluted by the others: [2]_ (Section 4.7) averages a few
    chosen channels rather than all of them; pass only those. Inherited from
    stumpy: trivial matches are excluded within ``ceil(window_size / 4)``
    points (the paper: ``L / 2``). Not implemented: the temporal constraint
    of [2]_ (Section 3.5); the sliding window already bounds the arcs.

    Change points: when the window fills, then after each point, the regime
    extraction of FLUSS runs on the curve of the window: the lowest point
    below ``threshold`` is a change point, the curve is masked from
    ``exclusion_factor * window_size`` points before it to one point less
    after it (as ``stumpy`` and ``FLUSSDetector``), and so on. Only
    points more than ``exclusion_factor * window_size`` points after the last
    reported change point are candidates, so that events are final and their
    positions increase. The paper does not specify how alarms are raised
    from the sliding curve; this rule is the one of the FLOSS wrapper of [3]_
    (BSD-3-Clause), except that the wrapper also accepts a later minimum
    before the last change point when it is far enough from every earlier
    one. On a series no longer than ``sliding_window_size``, both report
    the same change points, up to the curve of the first window, which the
    wrapper reads with indices shifted by one point. As in the batch
    extraction, a valley wider than
    the exclusion zone can give a second change point just past it; a larger
    ``exclusion_factor`` merges them. The first change point of a valley is
    reported as soon as the curve dips below ``threshold``, before the
    valley is complete, so it may sit before its lowest point. A position is
    first examined at the edge of the right exclusion zone, where the beta
    curve of stumpy overestimates the number of arcs expected without regime
    structure (by about a quarter at ``5 * window_size`` points from the end
    of a 10,000-point window, measured on white noise): the curve reads low
    there, which favours early alarms. As in ``FLUSSDetector``, the position
    is the start of the subsequence where the curve is lowest, which tends
    to precede the change by up to about ``window_size`` points.

    Events: ``position`` is the change point, ``detection_time`` the last
    point ingested, ``score`` the value of the curve at the change point
    (lower is stronger). :meth:`predict` on a series shorter than
    ``sliding_window_size`` runs the extraction once, on the curve of the
    whole series, as the evaluation protocol of [3]_ does; a stream fed by
    :meth:`update` emits nothing before its window is full.

    References
    ----------
    .. [1] Gharghabi, S., Ding, Y., Yeh, C.-C. M., Kamgar, K., Ulanova, L.,
       and Keogh, E. Matrix Profile VIII: Domain Agnostic Online Semantic
       Segmentation at Superhuman Performance Levels. IEEE ICDM 2017,
       pp. 117-126 (Section III-C).
    .. [2] Gharghabi, S., Yeh, C.-C. M., Ding, Y., Ding, W., Hibbing, P.,
       LaMunion, S., Kaplan, A., Crouter, S. E., and Keogh, E. Domain agnostic
       online semantic segmentation for multi-dimensional time series. Data
       Mining and Knowledge Discovery 33(1):96-130, 2019.
    .. [3] Ermshaus, A., Schäfer, P., and Leser, U. Raising the ClaSS of
       Streaming Time Series Segmentation. PVLDB 17(8):1953-1966, 2024
       (competitor setup; code: ermshaua/classification-score-stream).

    Examples
    --------
    FLOSS needs ``stumpy`` (``pip install "tsseg[fluss]"``).

    >>> import numpy as np
    >>> from tsseg.algorithms import FLOSSDetector
    >>> rng = np.random.default_rng(0)
    >>> t = np.arange(3000)
    >>> X = np.where(t < 1500, np.sin(t / 4), np.sign(np.sin(t / 9)))
    >>> X = X + 0.1 * rng.standard_normal(t.size)
    >>> det = FLOSSDetector(window_size=20, sliding_window_size=1000)  # doctest: +SKIP
    >>> events = np.concatenate(
    ...     [det.update(X[i : i + 100]) for i in range(0, 3000, 100)]
    ... )  # doctest: +SKIP
    >>> events["position"], events["detection_time"]  # doctest: +SKIP
    (array([1469, 1570]), array([1588, 1689]))

    The second change point lies just past the exclusion zone of the first:
    the valley of the curve around the change at 1500 is wider than
    ``exclusion_factor * window_size`` points (see Notes).
    """

    _tags = {
        "capability:univariate": True,
        "capability:multivariate": True,
        "online:memory": "window",
        "python_dependencies": ["stumpy"],
    }

    _parameter_schema = {
        "window_size": ParamDef(
            constraint=Interval(int, 3, None, Closed.LEFT),
            description="Subsequence length (about one period).",
        ),
        "sliding_window_size": ParamDef(
            constraint=Interval(int, 4, None, Closed.LEFT),
            description="Number of most recent points kept in the sliding window.",
        ),
        "threshold": ParamDef(
            constraint=Interval(float, 0, 1, Closed.BOTH),
            description="Corrected arc curve value below which a change is reported.",
        ),
        "exclusion_factor": ParamDef(
            constraint=Interval(int, 1, None, Closed.LEFT),
            description="Exclusion zones, in multiples of window_size.",
        ),
        "normalize": ParamDef(
            constraint=HasType((bool,)),
            description="Z-normalize the subsequences of the matrix profile.",
        ),
    }

    _stream_attributes = ("_buffer", "_streams", "_last_cp", "_profile")

    def __init__(
        self,
        *,
        window_size: int = 10,
        sliding_window_size: int = 10_000,
        threshold: float = 0.45,
        exclusion_factor: int = 5,
        normalize: bool = True,
        axis: int = 0,
    ) -> None:
        self.window_size = window_size
        self.sliding_window_size = sliding_window_size
        self.threshold = threshold
        self.exclusion_factor = exclusion_factor
        self.normalize = normalize
        super().__init__(axis=axis)

    # Stream -----------------------------------------------------------

    def _init_stream(self) -> None:
        if self._n_subsequences(self.sliding_window_size) <= 2 * self._zone():
            raise ValueError(
                f"sliding_window_size ({self.sliding_window_size}) leaves no "
                f"subsequence outside the exclusion zones: it must exceed "
                f"(2 * exclusion_factor + 1) * window_size - 1 = "
                f"{(2 * self.exclusion_factor + 1) * self.window_size - 1}"
            )
        self._buffer = np.empty((self.sliding_window_size, self.n_channels_))
        self._streams = None
        self._last_cp = None
        self._profile = None

    def _update(self, X: np.ndarray) -> np.ndarray:
        w = self.sliding_window_size
        events = []
        for i, x in enumerate(np.asarray(X, dtype=np.float64)):
            t = self.n_seen_ + i
            if self._streams is None:
                self._buffer[t] = x
                if t + 1 == w:
                    self._streams, cac = self._start_streams(self._buffer)
                    self._buffer = None
                    self._profile = cac
                    events.append(self._extract(cac, start=0, detection_time=t))
            else:
                for stream, value in zip(self._streams, x, strict=True):
                    stream.update(value)
                # A new array at each point: earlier snapshots stay unchanged.
                cac = np.mean([s.cac_1d_ for s in self._streams], axis=0)
                self._profile = cac
                events.append(self._extract(cac, start=t - w + 1, detection_time=t))
        if not events:
            return make_events([], [])
        return np.concatenate(events)

    @property
    def profile_(self) -> np.ndarray:
        """Corrected arc curve of the current sliding window (read-only)."""
        profile = self.__dict__.get("_profile")
        if profile is None:
            raise AttributeError("profile_ is set once the sliding window is full")
        view = profile.view()
        view.flags.writeable = False
        return view

    def _finish_stream(self) -> np.ndarray:
        n = self.n_seen_
        if self._streams is not None or self._n_subsequences(n) <= 2 * self._zone():
            return make_events([], [])
        # The series ended before the window was full: one extraction on the
        # curve of the whole series (evaluation protocol of [3]).
        _, cac = self._start_streams(self._buffer[:n])
        return self._extract(cac, start=0, detection_time=n - 1)

    # Internals --------------------------------------------------------

    def _zone(self) -> int:
        return self.exclusion_factor * self.window_size

    def _n_subsequences(self, n: int) -> int:
        return n - self.window_size + 1

    def _start_streams(self, T: np.ndarray):
        """FLOSS streams of the channels of ``T`` and their mean curve."""
        import stumpy  # optional: checked at construction
        from stumpy.floss import _cac

        m = self.window_size
        iac = _iac_1d(self._n_subsequences(T.shape[0]))
        streams, curves = [], []
        for c in range(T.shape[1]):
            x = np.ascontiguousarray(T[:, c])
            mp = stumpy.stump(x, m=m, normalize=self.normalize)
            stream = stumpy.floss(
                mp,
                x,
                m=m,
                L=m,
                excl_factor=self.exclusion_factor,
                custom_iac=iac,
                normalize=self.normalize,
            )
            # stumpy.floss computes the curve at the first update only; the
            # curve of the initial window uses its right neighbours as they
            # are (-1, no right neighbour, counts as a link to itself).
            curves.append(
                _cac(
                    np.asarray(mp[:, 3], dtype=np.int64),
                    m,
                    bidirectional=False,
                    excl_factor=self.exclusion_factor,
                    custom_iac=iac,
                )
            )
            streams.append(stream)
        return streams, np.mean(curves, axis=0)

    def _extract(self, cac: np.ndarray, start: int, detection_time: int):
        """Regime extraction below ``threshold`` on the curve of the window.

        ``cac[i]`` is the curve at the global position ``start + i``. Points
        within ``exclusion_factor * window_size`` after the last reported
        change point, or before it, are not candidates.
        """
        zone = self._zone()
        profile = np.array(cac, dtype=np.float64)
        if self._last_cp is not None:
            first = self._last_cp + zone + 1 - start
            profile[: max(first, 0)] = np.inf
        locs = []
        while profile.size:
            loc = int(np.argmin(profile))
            if not profile[loc] < self.threshold:
                break
            locs.append(loc)
            profile[max(loc - zone, 0) : loc + zone] = np.inf
        if not locs:
            return make_events([], [])
        locs.sort()
        positions = np.asarray(locs, dtype=np.int64) + start
        self._last_cp = int(positions[-1])
        return make_events(
            positions, np.full(len(locs), detection_time), np.asarray(cac)[locs]
        )

    @classmethod
    def _get_test_params(cls, parameter_set: str = "default"):
        """Parameters for the generic tests: a window that fills quickly."""
        return {"sliding_window_size": 400}
