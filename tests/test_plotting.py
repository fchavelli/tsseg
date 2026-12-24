# SPDX-License-Identifier: AGPL-3.0-only
"""``tsseg.plotting.plot_segmentation``: what is drawn, and where."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from tsseg.plotting import plot_segmentation

STATES = np.repeat([0, 1, 0], [3, 3, 4])


@pytest.fixture
def plt():
    pyplot = pytest.importorskip("matplotlib.pyplot", reason="needs tsseg[plot]")
    pyplot.switch_backend("Agg")
    yield pyplot
    pyplot.close("all")


def _bands(ax):
    return [tuple(path.vertices[[0, 2], 0]) for path in ax.collections[0].get_paths()]


def _lines(ax, label):
    drawn = next(c for c in ax.collections if c.get_label() == label)
    return [segment[0, 0] for segment in drawn.get_segments()]


def test_matplotlib_is_needed_by_the_call_only():
    code = (
        "import sys; sys.modules['matplotlib'] = None\n"
        "from tsseg.plotting import plot_segmentation\n"
        "try: plot_segmentation([0, 1])\n"
        "except ImportError as error: assert 'tsseg[plot]' in str(error)\n"
        "else: raise AssertionError\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize("axis", [0, 1])
def test_each_argument_is_drawn_at_its_place(plt, axis):
    signal = np.arange(20.0).reshape(10, 2) + 20
    _, (other, ax) = plt.subplots(2)
    result = plot_segmentation(
        signal if axis == 0 else signal.T,
        [2, 6],
        states=STATES,
        true_change_points=[3, 6],
        alarm_times=[4, 8],
        axis=axis,
        ax=ax,
    )
    assert result is ax and not other.has_data()
    for channel in range(2):
        np.testing.assert_array_equal(ax.lines[channel].get_xdata(), np.arange(10))
        np.testing.assert_array_equal(ax.lines[channel].get_ydata(), signal[:, channel])
    # a boundary lies halfway between two points
    assert _bands(ax) == [(-0.5, 2.5), (2.5, 5.5), (5.5, 9.5)]
    assert _lines(ax, "Predicted change point") == [1.5, 5.5]
    assert _lines(ax, "True change point") == [2.5, 5.5]
    assert ax.lines[-1].get_xdata().tolist() == [4, 8]
    # a state keeps its colour and its number
    first, second, third = ax.collections[0].get_facecolors()
    assert (first == third).all() and (first != second).any()
    assert [text.get_text() for text in ax.texts] == ["0", "1", "0"]
    legend = [text.get_text() for text in ax.get_legend().get_texts()]
    assert legend == [
        "State 0",
        "State 1",
        "True change point",
        "Predicted change point",
        "Alarm",
    ]
    # bands and lines, drawn as fractions of the height, do not move the limits
    assert ax.get_xlim() == (-0.5, 9.5)
    assert ax.get_ylim()[0] > 15
    ax.figure.canvas.draw()


def test_series_alone_and_empty_detections(plt):
    ax = plot_segmentation([20, 21, 20], np.array([]), alarm_times=[])
    assert len(ax.lines) == 1 and not ax.collections and ax.get_legend() is None


def test_single_point_and_missing_values(plt):
    ax = plot_segmentation([25], states=[0])
    assert ax.get_xlim() == (-0.5, 0.5) and ax.lines[0].get_marker() == "."
    signal = [0.0, np.nan, 1.0]
    np.testing.assert_array_equal(
        plot_segmentation(signal).lines[0].get_ydata(), signal
    )


def test_irregular_index(plt):
    ax = plot_segmentation(
        [0, 1, 0, 0], [1, 3], states=[0, 1, 1, 0], time_index=[0, 1, 4, 9]
    )
    assert _bands(ax) == [(-0.5, 0.5), (0.5, 6.5), (6.5, 11.5)]
    assert _lines(ax, "Predicted change point") == [0.5, 6.5]


def test_dates_keep_their_time_zone(plt):
    from matplotlib.dates import num2date

    index = pd.date_range("2026-08-01 09:00", periods=4, freq="min", tz="Europe/Paris")
    ax = plot_segmentation([0, 1, 0, 0], [2], time_index=index)
    assert ax.xaxis.get_major_locator().tz == index.tz
    drawn = num2date(_lines(ax, "Predicted change point")[0], index.tz)
    assert drawn == index[2] - pd.Timedelta(seconds=30)
    ax.figure.canvas.draw()


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"axis": 2}, "axis"),
        ({"change_points": [0]}, "change_points"),
        ({"change_points": [3]}, "change_points"),
        ({"change_points": [1.5]}, "change_points"),
        ({"true_change_points": [[1]]}, "true_change_points"),
        ({"alarm_times": [-1]}, "alarm_times"),
        ({"states": [0, 1]}, "states"),
        ({"states": [0.5, 1, 2]}, "states"),
        ({"time_index": [1, 2]}, "time_index"),
        ({"time_index": [1, 1, 2]}, "time_index"),
        ({"time_index": [1, 2, np.nan]}, "time_index"),
        ({"time_index": ["a", "b", "c"]}, "time_index"),
    ],
)
def test_wrong_arguments_draw_nothing(plt, arguments, message):
    _, ax = plt.subplots()
    with pytest.raises(ValueError, match=message):
        plot_segmentation([20, 21, 20], ax=ax, **arguments)
    assert not ax.has_data()


@pytest.mark.parametrize("signal", [[], np.empty((2, 0)), 0.0, [[[0.0]]]])
def test_wrong_series(plt, signal):
    with pytest.raises(ValueError, match="X must be"):
        plot_segmentation(signal)
