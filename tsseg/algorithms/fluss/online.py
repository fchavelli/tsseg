# SPDX-License-Identifier: AGPL-3.0-only
"""FLOSS (Fast Low-cost Online Semantic Segmentation) online detector."""

from __future__ import annotations

import math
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


#: Subsequences needed since the last change point to read the curve: on fewer,
#: slow cycles raise false alarms.
_MIN_SUBSEQUENCES = 300


class _RightNeighbours:
    """Right nearest neighbours of the last subsequences of a stream.

    The one-directional matrix profile of ``stumpy.floss`` (same distances,
    same trivial matches excluded), on a stretch that grows up to ``capacity``
    subsequences and can lose its oldest ones: :meth:`forget`. Subsequences are
    named by the position of their first point in the stream.
    """

    def __init__(self, n_channels: int, m: int, capacity: int, normalize: bool):
        self.m = m
        self.capacity = capacity
        self.normalize = normalize
        self.gap = math.ceil(m / 4)  # stumpy's exclusion zone
        size = 2 * capacity + m
        self.points = np.empty((n_channels, size))
        self.mean = np.empty((n_channels, size))
        self.std = np.empty((n_channels, size))
        self.distance = np.empty((n_channels, size))
        self.right = np.empty((n_channels, size), dtype=np.int64)
        self.offset = 0  # position in the stream of the first column
        self.start = 0  # first column of the stretch
        self.end = 0  # number of columns that hold a point

    @property
    def first(self) -> int:
        """Position of the oldest subsequence."""
        return self.offset + self.start

    def __len__(self) -> int:
        return max(self.end - self.start - self.m + 1, 0)

    def forget(self, position: int) -> None:
        """Drop the subsequences that start before ``position``."""
        self.start = max(self.start, position - self.offset)

    def append(self, x: np.ndarray) -> None:
        """Ingest one point, and with it the subsequence that it ends."""
        if self.end == self.points.shape[1]:
            kept = slice(self.start, self.end)
            for array in (
                self.points,
                self.mean,
                self.std,
                self.distance,
                self.right,
            ):
                array[:, : self.end - self.start] = array[:, kept].copy()
            self.offset += self.start
            self.end -= self.start
            self.start = 0
        self.points[:, self.end] = x
        self.end += 1
        new = self.end - self.m  # column of the new subsequence
        if new < self.start:
            return
        self.start = max(self.start, new - self.capacity + 1)
        past = slice(self.start, max(new - self.gap + 1, self.start))
        for c, points in enumerate(self.points):
            query = points[new : self.end]
            mean, std = float(query.mean()), float(query.std())
            if np.all(query == query[0]):
                std = 0.0
            self.mean[c, new], self.std[c, new] = mean, std
            self.right[c, new] = self.offset + new  # none yet: itself
            self.distance[c, new] = np.inf
            if past.stop > past.start:
                distance = self._distances(c, past, query - mean, mean, std)
                closer = distance < self.distance[c, past]
                self.distance[c, past][closer] = distance[closer]
                self.right[c, past][closer] = self.offset + new

    def _distances(
        self, c: int, past: slice, query: np.ndarray, mean: float, std: float
    ) -> np.ndarray:
        """Squared distances of the centred ``query`` to the past subsequences."""
        m = self.m
        points = self.points[c, past.start : past.stop + m - 1] - mean
        product = np.correlate(points, query, mode="valid")
        means, stds = self.mean[c, past], self.std[c, past]
        if not self.normalize:
            shift = means - mean
            return m * (std * std + stds * stds + shift * shift) - 2.0 * product
        scale = std * stds
        flat = scale == 0.0
        distance = 2.0 * (m - product / np.where(flat, 1.0, scale))
        # As stumpy: 0 between two constant subsequences, sqrt(m) with one.
        distance[flat] = np.where((std == 0.0) & (stds[flat] == 0.0), 0.0, m)
        return distance


class FLOSSDetector(BaseOnlineSegmenter):
    """FLOSS, the online counterpart of FLUSS.

    FLOSS [1]_ keeps the last ``sliding_window_size`` points of a stream and,
    point by point, the right nearest neighbour of every subsequence of length
    ``window_size`` in that window (the one-directional matrix profile). Each
    neighbour link is an arc pointing forward in time; few arcs cross a
    regime change. The one-directional corrected arc curve (CAC\\ :sub:`1D`)
    divides the number of arcs crossing each point by the number expected
    without any regime structure (the IAC\\ :sub:`1D`), clipped to 1. Its first
    and last ``exclusion_factor * window_size`` values are set to 1. A change
    point is reported where the curve drops below ``threshold``. By default,
    the curve is read on the points since the last change point only, so that
    one change gives one alarm (``restart``).

    Parameters
    ----------
    window_size : int, default=10
        Subsequence length ``L``, about one period of the data (the paper's
        only parameter); also the unit of the exclusion zones. Default of
        :class:`~tsseg.algorithms.FLUSSDetector`.
    sliding_window_size : int, default=10_000
        Number of most recent points kept in the sliding window. With
        ``restart=False``, the stream emits nothing before it is full. Default
        of the streaming evaluation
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
    restart : bool, default=True
        ``True``: read the curve on the points since the last change point
        only (at most ``sliding_window_size``), as soon as they hold 300
        subsequences. ``False``: read it on the whole sliding window, once it
        is full, as the streaming evaluation of [3]_; one change then lowers
        the curve on a large part of the window and raises several alarms
        (see Notes).
    axis : int, default=0
        Time axis of the input.

    Attributes
    ----------
    profile_ : np.ndarray
        Corrected arc curve read at the last point ingested by :meth:`update`
        (mean over the channels; ends set to 1). ``profile_[i]`` is the curve
        at the subsequence that starts at point
        ``n_seen_ - window_size + 1 - len(profile_) + i``. It covers the
        subsequences since the last change point, or the whole sliding window
        with ``restart=False``; at the point that raises an alarm, it is the
        curve that raised it. Read-only snapshot: later points do not modify
        it. ``AttributeError`` while the curve is not read (too few points
        since the last change point, or window not full). Discarded by
        :meth:`reset_stream` and :meth:`fit`; :meth:`predict` does not change
        it.

    Notes
    -----
    **Curve.** The matrix profile is that of ``stumpy.floss`` (same distances
    and same trivial matches excluded, closer than ``ceil(window_size / 4)``
    points; the paper: ``L / 2``). Multivariate series use the mean of the
    curves of the channels (the multivariate framework of [2]_, Section 3.4,
    as ``FLUSSDetector(multivariate_strategy="cac_mean")``). A change seen by a
    few channels is diluted by the others: [2]_ (Section 4.7) averages a few
    chosen channels rather than all of them; pass only those. Not
    implemented: the temporal constraint of [2]_ (Section 3.5); the sliding
    window already bounds the arcs.

    **Alarms (default).** The paper does not specify how alarms are raised
    from the sliding curve; this rule is one of tsseg. The curve is read on
    the subsequences since the last change point (the start of the stream at
    first, and ``sliding_window_size`` points at most), once they are 300 and
    more than twice the exclusion zone of ``exclusion_factor * window_size``
    points. When its lowest value is below ``threshold``, that point is a
    change point and the stretch restarts there. The number of arcs expected
    without regime structure is exact for each length of the stretch (every
    subsequence linked to a random later one). An alarm thus comes at least
    ``exclusion_factor * window_size`` points after the change, and changes
    closer than about 300 points are missed.

    **Alarms with** ``restart=False``. When the window fills, then after each
    point, the regime extraction of FLUSS runs on the curve of the whole
    window: the lowest point below ``threshold`` is a change point, the curve
    is masked from ``exclusion_factor * window_size`` points before it to one
    point less after it (as ``stumpy`` and ``FLUSSDetector``), and so on. Only
    points more than ``exclusion_factor * window_size`` points after the last
    reported change point are candidates, so that events are final and their
    positions increase. This is the rule of the FLOSS wrapper of [3]_
    (BSD-3-Clause), except that the wrapper also accepts a later minimum
    before the last change point when it is far enough from every earlier
    one. On a series no longer than ``sliding_window_size``, both report
    the same change points, up to the curve of the first window, which the
    wrapper reads with indices shifted by one point. After a change, no arc
    comes from the older part of the window: the curve stays low on a large
    part of it, and one change gives an alarm every
    ``exclusion_factor * window_size`` points there, more than twenty with the
    default window. A position is first examined at the edge of the right
    exclusion zone, where the beta curve that ``stumpy`` fits overestimates
    the number of arcs expected without regime structure (by about a quarter
    at ``5 * window_size`` points from the end of a 10,000-point window,
    measured on white noise), which favours early alarms.

    **Events.** ``position`` is the change point, ``detection_time`` the last
    point ingested, ``score`` the value of the curve at the change point
    (lower is stronger). The change point is reported as soon as the curve
    dips below ``threshold``, before the valley is complete. As in
    ``FLUSSDetector``, the position is the start of the subsequence where the
    curve is lowest, which tends to precede the change by up to about
    ``window_size`` points. When a series ends before the curve is read once,
    :meth:`predict` runs the regime extraction once on the curve of the
    whole series, as the evaluation protocol of [3]_ does; :meth:`update`
    emits nothing.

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
    >>> det = FLOSSDetector(window_size=20, sliding_window_size=1000)
    >>> events = np.concatenate(
    ...     [det.update(X[i : i + 100]) for i in range(0, 3000, 100)]
    ... )
    >>> events["position"], events["detection_time"]
    (array([1469]), array([1588]))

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
        "restart": ParamDef(
            constraint=HasType((bool,)),
            description="Read the curve since the last change point only.",
        ),
    }

    _stream_attributes = (
        "_buffer",
        "_streams",
        "_neighbours",
        "_harmonic",
        "_last_cp",
        "_profile",
    )

    def __init__(
        self,
        *,
        window_size: int = 10,
        sliding_window_size: int = 10_000,
        threshold: float = 0.45,
        exclusion_factor: int = 5,
        normalize: bool = True,
        restart: bool = True,
        axis: int = 0,
    ) -> None:
        self.window_size = window_size
        self.sliding_window_size = sliding_window_size
        self.threshold = threshold
        self.exclusion_factor = exclusion_factor
        self.normalize = normalize
        self.restart = restart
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
        self._buffer = self._streams = self._neighbours = self._harmonic = None
        self._last_cp = None
        self._profile = None
        if self.restart:
            k = self._n_subsequences(self.sliding_window_size)
            self._neighbours = _RightNeighbours(
                self.n_channels_, self.window_size, k, self.normalize
            )
            self._harmonic = np.concatenate([[0.0], np.cumsum(1.0 / np.arange(1, k))])
        else:
            self._buffer = np.empty((self.sliding_window_size, self.n_channels_))

    def _update(self, X: np.ndarray) -> np.ndarray:
        if self.restart:
            return self._update_since_last_change(np.asarray(X, dtype=np.float64))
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

    def _update_since_last_change(self, X: np.ndarray) -> np.ndarray:
        neighbours, zone, needed = self._neighbours, self._zone(), self._needed()
        positions, times, scores = [], [], []
        for t, x in enumerate(X, start=self.n_seen_):
            neighbours.append(x)
            self._profile = None
            if len(neighbours) < needed:
                continue
            self._profile = curve = self._curve_since_last_change()
            lowest = int(np.argmin(curve))
            if zone <= lowest and curve[lowest] < self.threshold:
                position = neighbours.first + lowest
                neighbours.forget(position)
                self._last_cp = position
                positions.append(position)
                times.append(t)
                scores.append(curve[lowest])
        return make_events(positions, times, scores)

    def _needed(self) -> int:
        """Number of subsequences from which the curve is read."""
        k = self._n_subsequences(self.sliding_window_size)
        return max(min(_MIN_SUBSEQUENCES, k), 2 * self._zone() + 1)

    def _curve_since_last_change(self) -> np.ndarray:
        """Corrected arc curve of the stretch, mean over the channels.

        The arcs expected without regime structure are counted exactly, each
        subsequence being linked to a random later one: the length of the
        stretch changes at each point, and stumpy's beta curve is fitted to
        one length.
        """
        neighbours, zone = self._neighbours, self._zone()
        n = len(neighbours)
        after = np.arange(n - 1, -1, -1)  # subsequences after each one
        harmonic = self._harmonic[:n]
        expected = after * (harmonic[-1] - harmonic[np.maximum(after - 1, 0)])
        columns = slice(neighbours.start, neighbours.start + n)
        curve = np.zeros(n)
        for right in neighbours.right[:, columns] - neighbours.first:
            arcs = np.cumsum(1 - np.bincount(right, minlength=n))
            curve[zone : n - zone] += np.minimum(
                arcs[zone : n - zone] / expected[zone : n - zone], 1.0
            )
        curve /= self.n_channels_
        curve[:zone] = curve[n - zone :] = 1.0
        return curve

    @property
    def profile_(self) -> np.ndarray:
        """Corrected arc curve read at the last point (read-only)."""
        profile = self.__dict__.get("_profile")
        if profile is None:
            raise AttributeError(
                "profile_ is set when the curve is read: once the sliding window "
                "is full, or with restart=True once enough points follow the last "
                "change point"
            )
        view = profile.view()
        view.flags.writeable = False
        return view

    def _finish_stream(self) -> np.ndarray:
        n = self.n_seen_
        if self._n_subsequences(n) <= 2 * self._zone():
            return make_events([], [])
        if self.restart:
            if self._n_subsequences(n) >= self._needed():
                return make_events([], [])
            points = self._neighbours.points[:, :n].T
        elif self._streams is not None:
            return make_events([], [])
        else:
            points = self._buffer[:n]
        # The series ended before the curve was read: one extraction on the
        # curve of the whole series (evaluation protocol of [3]).
        _, cac = self._start_streams(points)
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
