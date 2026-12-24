# SPDX-License-Identifier: AGPL-3.0-only
"""Draw a series with its segmentation. Needs Matplotlib (``tsseg[plot]``)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from matplotlib.artist import Artist
    from matplotlib.axes import Axes

__all__ = ["plot_segmentation"]

# Colours of the demo application; states beyond the tenth reuse them.
_STATE_COLORS = (
    "#a5d0f3",
    "#faae75",
    "#acdca8",
    "#cdb8ee",
    "#f3d27a",
    "#f4b3c8",
    "#9fdcd6",
    "#d9c2a5",
    "#c3cad4",
    "#cfe39a",
)
_CHANNEL_COLORS = ("#1f2328", "#59636e", "#8c959f", "#424a53", "#6e7781", "#afb8c1")
_TRUE_COLOR, _PREDICTED_COLOR, _ALARM_COLOR = "#59636e", "#2f5fb3", "#c2410c"
_TEXT_COLOR = "#424a53"

# Narrowest band, as a fraction of the axis, that shows the number of its state.
_MIN_LABELLED_WIDTH = 0.025


def _positions(values: Any, first: int, n: int, name: str) -> np.ndarray:
    positions = np.asarray([] if values is None else values)
    if positions.size == 0:
        return np.empty(0, dtype=np.intp)
    if positions.ndim != 1 or positions.dtype.kind not in "iu":
        raise ValueError(f"{name} must be a one-dimensional sequence of integers")
    if positions.min() < first or positions.max() >= n:
        raise ValueError(f"{name} must lie between {first} and {n - 1}")
    return positions.astype(np.intp)


def _coordinates(time_index: Any, n: int) -> tuple[np.ndarray, np.ndarray, Any]:
    """Abscissas of the points and of the ``n + 1`` edges around them, and dates."""
    from matplotlib.dates import date2num
    from pandas import DatetimeIndex, Index

    index = Index(np.arange(n) if time_index is None else time_index)
    if len(index) != n:
        raise ValueError(f"time_index has {len(index)} values for {n} time points")
    dates = index if isinstance(index, DatetimeIndex) else None
    if dates is None and index.dtype.kind not in "iuf":
        raise ValueError("time_index must hold numbers or dates")
    x = np.asarray(index if dates is None else date2num(index), dtype=float)
    if not np.isfinite(x).all() or np.any(np.diff(x) <= 0):
        raise ValueError("time_index must be finite and strictly increasing")
    middles = (x[:-1] + x[1:]) / 2
    first, last = (x[0] - middles[0], x[-1] - middles[-1]) if n > 1 else (-0.5, 0.5)
    return x, np.r_[x[0] + first, middles, x[-1] + last], dates


def plot_segmentation(
    X: Any,
    change_points: Any = None,
    *,
    states: Any = None,
    true_change_points: Any = None,
    alarm_times: Any = None,
    time_index: Any = None,
    axis: int = 0,
    ax: Axes | None = None,
) -> Axes:
    """Plot a series with its change points, its states and the alarms.

    Every argument but ``X`` is optional: what is given is drawn. A change point
    is a line between the last point of a segment and the first of the next. A
    state is a coloured band, with its number where the band is wide enough.

    Parameters
    ----------
    X : array-like of shape (n_timepoints,) or (n_timepoints, n_channels)
        The series. Its channels share the axes; a missing value leaves a gap.
    change_points : array-like of int, optional
        Predicted change points, as returned by ``predict``: the first point of
        each new segment, without ``0`` and ``n_timepoints``.
    states : array-like of int of shape (n_timepoints,), optional
        State of each time point, predicted or true. A state keeps its colour
        wherever it comes back.
    true_change_points : array-like of int, optional
        Reference change points, drawn as thick dotted lines.
    alarm_times : array-like of int, optional
        Points at which an online detector raised its alarms, that is
        ``events["detection_time"]``; ``change_points`` then receives
        ``events["position"]``.
    time_index : array-like of numbers or dates, optional
        Strictly increasing abscissa of the points; default: their position.
        The other arguments remain positions.
    axis : {0, 1}, default=0
        Time axis of a two-dimensional ``X``.
    ax : matplotlib.axes.Axes, optional
        Where to draw; default: a new figure.

    Returns
    -------
    matplotlib.axes.Axes
        The axes, with the legend above them.

    Raises
    ------
    ImportError
        If Matplotlib is not installed.
    ValueError
        If the arguments do not match the length of the series.

    Examples
    --------
    >>> from tsseg.algorithms import PeltDetector
    >>> from tsseg.algorithms.utils import extract_cps
    >>> from tsseg.data.datasets import load_mocap
    >>> from tsseg.plotting import plot_segmentation
    >>> X, y = load_mocap()
    >>> change_points = PeltDetector(pen_scale="bic").fit_predict(X)
    >>> ax = plot_segmentation(
    ...     X, change_points, states=y, true_change_points=extract_cps(y)
    ... )
    >>> ax.figure.savefig("segmentation.pdf")  # doctest: +SKIP
    """
    try:
        from matplotlib import pyplot as plt
        from matplotlib.patches import Patch
        from matplotlib.patheffects import withStroke
    except ModuleNotFoundError as error:
        raise ImportError(
            "plot_segmentation requires Matplotlib: pip install 'tsseg[plot]'"
        ) from error

    signal = np.asarray(X, dtype=float)
    if axis not in (0, 1):
        raise ValueError(f"axis must be 0 or 1, got {axis}")
    if signal.ndim not in (1, 2) or signal.size == 0:
        raise ValueError("X must be a non-empty one- or two-dimensional series")
    if signal.ndim == 1:
        signal = signal[:, None]
    elif axis == 1:
        signal = signal.T
    n = len(signal)
    predicted = _positions(change_points, 1, n, "change_points")
    reference = _positions(true_change_points, 1, n, "true_change_points")
    alarms = _positions(alarm_times, 0, n, "alarm_times")
    labels = None if states is None else np.asarray(states)
    if labels is not None and (labels.shape != (n,) or labels.dtype.kind not in "iu"):
        raise ValueError(f"states must hold one integer for each of the {n} points")
    x, edges, dates = _coordinates(time_index, n)

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 3), layout="constrained")
    # Horizontal position in data units, vertical position as a fraction of the axes.
    full_height = ax.get_xaxis_transform()
    handles: list[Artist] = []

    for channel, values in enumerate(signal.T):
        color = _CHANNEL_COLORS[channel % len(_CHANNEL_COLORS)]
        marker = "." if n == 1 else None
        ax.plot(x, values, color=color, lw=1, marker=marker, label=f"Channel {channel}")
    if labels is not None:
        starts = np.r_[0, np.flatnonzero(np.diff(labels)) + 1]
        left, right = edges[starts], edges[np.r_[starts[1:], n]]
        numbers = labels[starts].tolist()
        colors = {
            k: _STATE_COLORS[k % len(_STATE_COLORS)] for k in sorted(set(numbers))
        }
        ax.broken_barh(
            list(zip(left, right - left, strict=True)),
            (0, 1),
            transform=full_height,
            facecolors=[colors[k] for k in numbers],
            alpha=0.55,
            lw=0,
            zorder=0.5,
        )
        for k, a, b in zip(numbers, left, right, strict=True):
            if b - a >= _MIN_LABELLED_WIDTH * (edges[-1] - edges[0]):
                ax.text(
                    (a + b) / 2,
                    0.97,
                    str(k),
                    transform=full_height,
                    color=_TEXT_COLOR,
                    fontsize="small",
                    ha="center",
                    va="top",
                    clip_on=True,
                    zorder=3.5,
                    path_effects=[withStroke(linewidth=2.5, foreground="white")],
                )
        if len(colors) <= len(_STATE_COLORS):
            handles += [
                Patch(facecolor=color, alpha=0.55, label=f"State {k}")
                for k, color in colors.items()
            ]
    for points, label, color, width in (
        (reference, "True change point", _TRUE_COLOR, 2),
        (predicted, "Predicted change point", _PREDICTED_COLOR, 1.25),
    ):
        if points.size:
            lines = ax.vlines(
                edges[points],
                0,
                1,
                transform=full_height,
                colors=color,
                linestyles=":" if color == _TRUE_COLOR else "-",
                lw=width,
                label=label,
                zorder=3,
            )
            handles.append(lines)
    if alarms.size:
        handles += ax.plot(
            x[alarms],
            np.full(alarms.size, 0.06),
            transform=full_height,
            color=_ALARM_COLOR,
            ls="none",
            marker="D",
            ms=6,
            mec="white",
            label="Alarm",
            zorder=4,
        )

    if dates is not None:
        ax.xaxis_date(tz=dates.tz)
    ax.set_xlim(edges[0], edges[-1])
    if handles:
        ax.legend(
            handles=handles,
            loc="lower left",
            bbox_to_anchor=(0, 1),
            ncols=6,
            frameon=False,
            fontsize="small",
            borderaxespad=0.2,
        )
    return ax
