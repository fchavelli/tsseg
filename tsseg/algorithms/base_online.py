# SPDX-License-Identifier: AGPL-3.0-only
"""Base class for online (streaming) change point detectors.

An online detector ingests a series point by point, or block by block, with
:meth:`BaseOnlineSegmenter.update`, and emits each change point once, as an
*event* that records where the new segment starts and when the detector
decided it. It remains a :class:`~tsseg.algorithms.base.BaseSegmenter`:
:meth:`~BaseOnlineSegmenter.predict` replays the stream on a whole series and
returns the change point positions, so offline metrics and batch pipelines
apply unchanged.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from copy import deepcopy
from typing import Any, TypeVar

import numpy as np
from numpy.typing import ArrayLike

from .base import BaseSegmenter

__all__ = ["EVENT_DTYPE", "BaseOnlineSegmenter", "make_events"]

_OnlineSegmenterT = TypeVar("_OnlineSegmenterT", bound="BaseOnlineSegmenter")

#: Structured dtype of the events returned by :meth:`BaseOnlineSegmenter.update`.
#:
#: ``position``
#:     Index of the first point of the new segment, counted from the start of
#:     the stream (the batch change point convention).
#: ``detection_time``
#:     Index of the last point ingested when the event was emitted. The
#:     detection delay is ``detection_time - position``.
#: ``score``
#:     Detector statistic at emission, ``NaN`` when the method has none.
EVENT_DTYPE = np.dtype(
    [("position", np.int64), ("detection_time", np.int64), ("score", np.float64)]
)


def make_events(
    positions: ArrayLike,
    detection_times: ArrayLike,
    scores: ArrayLike | None = None,
) -> np.ndarray:
    """Build an event array of dtype :data:`EVENT_DTYPE`.

    Parameters
    ----------
    positions, detection_times : array-like of int
        Event positions and detection times, of the same length.
    scores : array-like of float, optional
        Event scores; ``NaN`` when omitted.

    Returns
    -------
    np.ndarray
        One-dimensional structured array of dtype :data:`EVENT_DTYPE`.
    """
    positions = np.asarray(positions, dtype=np.int64).reshape(-1)
    detection_times = np.asarray(detection_times, dtype=np.int64).reshape(-1)
    if positions.shape != detection_times.shape:
        raise ValueError("positions and detection_times must have the same length")
    events = np.empty(positions.shape[0], dtype=EVENT_DTYPE)
    events["position"] = positions
    events["detection_time"] = detection_times
    if scores is None:
        events["score"] = np.nan
    else:
        events["score"] = np.asarray(scores, dtype=np.float64).reshape(-1)
    return events


#: Replay of calibration points: see :meth:`_CalibratedThreshold.observe`.
_Replay = Callable[[list[Any], float], tuple[float, "int | None"]]


class _CalibratedThreshold:
    """Detection threshold set on the first points of a stream.

    The training-period rule of Romano et al. (2023, Section 5): the first
    ``n_points`` points raise no alarm, and the threshold is then ``factor``
    times the largest statistic seen on them, but never below ``floor`` (the
    threshold calibrated on white noise). Points are counted from the start
    of the stream; ``n_points=0`` keeps ``floor`` from the first point.

    The rule assumes a training period without change. When its largest
    statistic would raise the threshold, the period is cut at the change
    estimated when the statistic first exceeds half of it (early, where the
    sparse grid of gridcp is still dense), and each side is analysed on its
    own. If their largest statistic is at most half the first one, a change
    explains it, and the two sides set the threshold. The statistic of an
    oscillating or autocorrelated stream stays high on the sides, and still
    raises the threshold.
    """

    __slots__ = ("floor", "n_points", "factor", "peak", "value", "points")

    def __init__(self, floor: float, n_points: int, factor: float) -> None:
        self.floor = float(floor)
        self.n_points = int(n_points)
        self.factor = float(factor)
        self.peak = 0.0
        self.value = math.inf if self.n_points > 0 else self.floor
        self.points: list[Any] = []

    def observe(
        self, t: int, statistic: float, point: Any, replay: _Replay, start: int
    ) -> None:
        """Record point ``t`` of the stream and the statistic after it.

        ``replay(points, level)`` analyses points from scratch and returns the
        largest statistic and the position of the first one above ``level``
        (``None`` without any). ``start`` is the number of points before which
        the detector has no statistic.
        """
        self.points.append(point)
        if math.isfinite(statistic) and statistic > self.peak:
            self.peak = statistic
        if t < self.n_points - 1:
            return
        if self.factor * self.peak > self.floor:
            self._leave_out_a_change(replay, start)
        self.value = max(self.floor, self.factor * self.peak)
        self.points = []

    def _leave_out_a_change(self, replay: _Replay, start: int) -> None:
        _, change = replay(self.points, 0.5 * self.peak)
        if change is None or not 0 < change < self.n_points:
            return
        sides = self.points[:change], self.points[change:]
        if max(map(len, sides)) <= start:
            return  # no side is long enough to have a statistic
        peak = max(replay(side, math.inf)[0] for side in sides)
        if peak <= 0.5 * self.peak:
            self.peak = peak


class _StartScaler:
    """Divides each channel by its standard deviation on the start of the stream.

    The first ``n_points`` points are held back, then returned together, scaled:
    a detector fed with :meth:`scale` sees the whole stream on one scale. With
    ``centre``, the mean of these points is subtracted too. A channel that is
    constant on them is not divided.
    """

    def __init__(self, n_points: int, centre: bool = True) -> None:
        self.n_points = int(n_points)
        self.centre = centre
        self.held: np.ndarray | None = None
        self.location: np.ndarray | None = None
        self.deviation: np.ndarray | None = None

    def scale(self, X: np.ndarray, start: int) -> tuple[np.ndarray, int]:
        """Scale a block that starts at the index ``start``.

        Returns the points ready for the detector and the index of the first.
        """
        if self.deviation is None:
            if self.held is not None:
                X = np.concatenate([self.held, X])
                start = 0
            if len(X) < self.n_points:
                self.held = np.array(X)
                return X[:0], 0
            self._estimate(X[: self.n_points])
        return (X - self.location) / self.deviation, start

    def flush(self) -> np.ndarray:
        """Scale the points held back when the series ends before ``n_points``."""
        X, self.held = self.held, None
        if X is None:
            return np.empty((0, 0))
        self._estimate(X)
        scaled: np.ndarray = (X - self.location) / self.deviation
        return scaled

    def _estimate(self, X: np.ndarray) -> None:
        self.held = None
        mean = X.mean(axis=0)
        deviation = X.std(axis=0, ddof=1) if len(X) > 1 else np.zeros(X.shape[1])
        # Rounding leaves a tiny deviation on a constant channel.
        constant = deviation <= 1e-12 * np.abs(X).max(axis=0)
        self.deviation = np.where(constant, 1.0, deviation)
        self.location = mean if self.centre else np.zeros_like(mean)


class _CalibratedStream:
    """The stream of a detector whose threshold is a :class:`_CalibratedThreshold`.

    A mixin of :class:`BaseOnlineSegmenter`. The detector gives a new analysis
    (:meth:`_new_stream`; ``n_points`` is the length of the stretch when it is
    a side of the calibration period, ``None`` otherwise), feeds it one point
    (:meth:`_step`), and reads its statistic on the scale of the threshold
    (:meth:`_level`).
    """

    #: Name of the threshold of the stream.
    _threshold_attribute = "threshold"
    #: Points ingested before the current block (:class:`BaseOnlineSegmenter`).
    n_seen_: int

    def _new_stream(self, n_points: int | None = None) -> Any:
        raise NotImplementedError

    def _step(self, stream: Any, point: Any, t: int) -> list[tuple[int, float]]:
        raise NotImplementedError

    def _level(self, stream: Any) -> float:
        return float(stream.statistic)

    def _first_statistic(self) -> int:
        """Number of points before which the statistic is not defined."""
        return 1

    def _start_calibrated_stream(
        self, floor: float, n_points: int, factor: float
    ) -> None:
        self._calibration = _CalibratedThreshold(floor, n_points, factor)
        self._stream = self._new_stream()
        setattr(self._stream, self._threshold_attribute, self._calibration.value)

    def _replay(self, points: list[Any], level: float) -> tuple[float, int | None]:
        """See :meth:`_CalibratedThreshold.observe`."""
        whole = len(points) >= self._calibration.n_points
        stream = self._new_stream(None if whole else len(points))
        setattr(stream, self._threshold_attribute, level)
        peak = 0.0
        for t, point in enumerate(points):
            found = self._step(stream, point, t)
            if found:
                return peak, found[0][0]
            statistic = self._level(stream)
            if math.isfinite(statistic):
                peak = max(peak, statistic)
        return peak, None

    def _update_calibrated(
        self, points: Iterable[Any], start: int | None = None
    ) -> np.ndarray:
        """Feed the points (which the stream may keep) and return the events.

        ``start`` is the index of the first point (``n_seen_`` by default).
        """
        if start is None:
            start = self.n_seen_
        stream, calibration = self._stream, self._calibration
        positions, times, scores = [], [], []
        for t, point in enumerate(points, start=start):
            for position, score in self._step(stream, point, t):
                positions.append(position)
                times.append(t)
                scores.append(score)
            if t < calibration.n_points:
                calibration.observe(
                    t,
                    self._level(stream),
                    point,
                    self._replay,
                    self._first_statistic(),
                )
                setattr(stream, self._threshold_attribute, calibration.value)
        return make_events(positions, times, scores)


class _EventLog:
    """Event array with spare capacity for the next events.

    ``storage`` is ``(array, size)`` while the array is private to the stream:
    its first ``size`` entries are events. It becomes ``(array, None)`` once
    the array has been handed out: every entry is then an event, and the
    stream no longer writes to the array.
    """

    __slots__ = ("storage",)

    def __init__(self, array: np.ndarray, size: int | None = None) -> None:
        self.storage = array, size

    def snapshot(self) -> np.ndarray:
        """Hand out the events as an array without spare capacity."""
        array, size = self.storage
        if size is not None:
            if size < len(array):
                array = array[:size].copy()
            self.storage = array, None
        return array


class BaseOnlineSegmenter(BaseSegmenter):
    """Base class for online change point detectors.

    Subclasses implement :meth:`_init_stream` (create the stream state from the
    parameters and, if any, the fitted state) and :meth:`_update` (ingest a
    block of points and return the events it emits). They may override
    :meth:`_finish_stream`, called by :meth:`predict` once a finite series has
    been ingested, and list their stream state attributes in
    ``_stream_attributes`` so that :meth:`reset_stream` discards them.

    Events are final once emitted (append-only log): their positions are
    strictly increasing, their detection times non-decreasing, and
    ``0 < position <= detection_time < n_seen_``. Positions are global, counted
    from the start of the stream.

    Online detectors take no number of change points (``n_cps`` has no meaning
    on an unbounded stream): the tag ``capability:guided`` is
    ``False``. The tag ``online:memory`` declares how the stream state grows
    with the number of points ingested: ``"constant"``, ``"window"`` (bounded
    by a sliding window) or ``"growing"``.
    This tag excludes the append-only ``events_`` log, which uses O(number
    of events) memory; it does not promise bounded total process memory.

    Attributes
    ----------
    n_seen_ : int
        Number of points ingested since the start of the stream.
    events_ : np.ndarray
        Every event emitted since the start of the stream, of dtype
        :data:`EVENT_DTYPE`. Reading it may copy the log; later events go to
        a new array, not to the one returned.
    n_channels_ : int
        Number of channels of the stream, fixed by its first block.
    """

    _tags = {
        "capability:online": True,
        "online:memory": "constant",
        "fit_is_empty": True,
        "returns_dense": True,
        "detector_type": "change_point_detection",
        "capability:non_guided": True,
        "capability:guided": False,
    }

    #: Attributes that hold the stream state of a subclass, discarded by
    #: :meth:`reset_stream` and rebuilt by :meth:`_init_stream`.
    _stream_attributes: tuple[str, ...] = ()

    n_seen_: int
    _stream_started: bool

    def __init__(self, axis: int) -> None:
        super().__init__(axis=axis)
        self._clear_stream()

    @property
    def events_(self) -> np.ndarray:
        """Return all emitted events as a writable structured array."""
        return self._event_log.snapshot()

    @events_.setter
    def events_(self, events: np.ndarray) -> None:
        self._event_log = _EventLog(events)

    def __getstate__(self) -> dict[str, Any]:
        # Keep the original checkpoint layout and exclude spare capacity.
        events = self.events_
        state = dict(super().__getstate__())
        state.pop("_event_log")
        state["events_"] = events
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        state = state.copy()
        events = state.pop("events_")
        super().__setstate__(state)
        self.events_ = events

    # Public API -------------------------------------------------------

    def fit(
        self: _OnlineSegmenterT,
        X: Any,
        y: Any | None = None,
        axis: int | None = None,
    ) -> _OnlineSegmenterT:
        """Fit the detector (warm-up or calibration) and restart the stream."""
        self.reset_stream()
        return super().fit(X, y, axis=axis)

    def update(self, X: Any, axis: int | None = None) -> np.ndarray:
        """Ingest new points and return the events emitted meanwhile.

        Parameters
        ----------
        X : float, np.ndarray, pd.Series or pd.DataFrame
            New points, with the conventions of :meth:`predict`: a scalar is one
            univariate point, a 1D array holds ``k`` univariate points and a 2D
            array ``k`` points of ``n_channels`` channels (one multivariate
            point is ``(1, n_channels)`` with ``axis=0``). Any split of a series
            into consecutive blocks emits the same events.
        axis : int, optional
            Time axis of ``X``; defaults to the ``axis`` of the constructor.

        Returns
        -------
        np.ndarray
            Events emitted during this call, of dtype :data:`EVENT_DTYPE`; they
            are also appended to ``events_``.
        """
        if not self.get_tag("fit_is_empty"):
            self._check_is_fitted()
        if axis is None:
            axis = self.axis
        if np.ndim(X) == 0:
            X = np.asarray(X).reshape(1)
            axis = 0
        self._check_X(X, axis, allow_empty=True)
        X_inner = np.asarray(self._convert_X(X, axis))

        if not self._stream_started:
            self._start_stream(X_inner.shape[1])
        elif X_inner.shape[1] != self.n_channels_:
            raise ValueError(
                f"{self.__class__.__name__} was streamed {self.n_channels_} "
                f"channel(s), got a block of {X_inner.shape[1]}"
            )

        if X_inner.shape[0] == 0:
            return make_events([], [])

        start = self.n_seen_
        events = self._update(X_inner)
        self._log(events, start=start, stop=start + X_inner.shape[0])
        self.n_seen_ = start + X_inner.shape[0]
        return events.copy()

    def predict(self, X: Any, axis: int | None = None) -> np.ndarray:
        """Replay a stream on a whole series and return the change points.

        The stream restarts from the post-``fit`` state on a copy of the
        detector (the stream of ``self`` is left untouched), ingests ``X`` and
        is then closed, since the series is finite (see
        :meth:`_finish_stream`).

        Returns
        -------
        np.ndarray
            Sorted change point positions (``events_["position"]`` of the
            replay), without 0 or ``n``.
        """
        if not self.get_tag("fit_is_empty"):
            self._check_is_fitted()
        replay = self._copy_without_stream()
        replay.update(X, axis=axis)
        n_seen = replay.n_seen_
        events = replay._finish_stream()
        replay._log(events, start=0, stop=n_seen)
        return replay.events_["position"].astype(np.int64)

    def reset_stream(self: _OnlineSegmenterT) -> _OnlineSegmenterT:
        """Restart the stream, keeping the parameters and the fitted state."""
        for name in self._stream_attributes:
            self.__dict__.pop(name, None)
        self._clear_stream()
        return self

    # Hooks for subclasses ---------------------------------------------

    def _init_stream(self) -> None:
        """Create the stream state; ``n_channels_`` is already set."""

    def _update(self, X: np.ndarray) -> np.ndarray:
        """Ingest ``X`` (``(k, n_channels_)``) and return the events emitted.

        ``self.n_seen_`` is the global index of ``X[0]`` during the call.
        """
        raise NotImplementedError

    def _finish_stream(self) -> np.ndarray:
        """Events to emit when a finite series ends (none by default).

        Called by :meth:`predict` after the whole series has been ingested,
        e.g. for a detector whose warm-up is longer than the series. Detection
        times must not exceed ``n_seen_ - 1``.
        """
        return make_events([], [])

    def _predict(self, X: np.ndarray) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError("online detectors predict by replaying update")

    # Internals --------------------------------------------------------

    def _clear_stream(self) -> None:
        self.n_seen_ = 0
        self.events_ = make_events([], [])
        self._stream_started = False

    def _start_stream(self, n_channels: int) -> None:
        fitted = getattr(self, "metadata_", {}).get("n_channels")
        if not self.get_tag("fit_is_empty") and fitted not in (None, n_channels):
            raise ValueError(
                f"{self.__class__.__name__} was fitted on {fitted} channel(s), "
                f"got a stream of {n_channels}"
            )
        self.n_channels_ = n_channels
        # The length of a stream is unknown: constraints in n_samples are skipped.
        self._data_context = {"n_channels": n_channels}
        self._validate_parameter_schema()
        self._init_stream()
        self._stream_started = True

    def _copy_without_stream(self: _OnlineSegmenterT) -> _OnlineSegmenterT:
        skip = set(self._stream_attributes) | {"_event_log"}
        state = {k: v for k, v in self.__dict__.items() if k not in skip}
        replay = self.__class__.__new__(self.__class__)
        replay.__dict__.update(deepcopy(state))
        replay._clear_stream()
        return replay

    def _log(self, events: np.ndarray, start: int, stop: int) -> None:
        """Check the event contract, then append ``events`` to ``events_``."""
        name = self.__class__.__name__
        if (
            not isinstance(events, np.ndarray)
            or events.dtype != EVENT_DTYPE
            or events.ndim != 1
        ):
            raise TypeError(f"{name}._update must return a 1D EVENT_DTYPE array")
        if len(events) == 0:
            return
        history, private_size = self._event_log.storage
        size = len(history) if private_size is None else private_size
        pos, det = events["position"], events["detection_time"]
        prev_pos = history["position"][size - 1] if size else 0
        prev_det = history["detection_time"][size - 1] if size else 0
        ok = (
            np.all(pos > 0)
            and np.all(pos <= det)
            and np.all(det >= start)
            and np.all(det < stop)
            and pos[0] > prev_pos
            and det[0] >= prev_det
            and np.all(np.diff(pos) > 0)
            and np.all(np.diff(det) >= 0)
        )
        if not ok:
            raise RuntimeError(
                f"{name} emitted events that break the online contract "
                f"(points {start} to {stop - 1}): {events.tolist()}"
            )
        new_size = size + len(events)
        if new_size > len(history):
            # Grow a private log geometrically. A published array stays a
            # writable snapshot, so the first append after a read starts a
            # new array with just enough space.
            capacity = new_size if private_size is None else max(new_size, 2 * size)
            array = np.empty(capacity, dtype=EVENT_DTYPE)
            array[:size] = history[:size]
            history = array
        history[size:new_size] = events
        self._event_log = _EventLog(history, new_size)
