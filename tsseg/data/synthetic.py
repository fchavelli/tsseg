# SPDX-License-Identifier: AGPL-3.0-only
"""Small synthetic time series with known segmentation ground truth."""

from collections.abc import Sequence
from numbers import Integral

import numpy as np

_STATES = {
    "level": (0, 1),
    "variance": (0, 1),
    "slope": (0, 1),
    "shape": (0, 1),
    "dependence": (0, 1),
    "recurrence": (0, 1, 0),
    "no_change": (0,),
}


def _positive_integer(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return int(value)


def make_synthetic_series(
    regime: str = "level",
    *,
    segment_lengths: Sequence[int] | np.ndarray | None = None,
    n_channels: int = 2,
    random_state: int | np.random.Generator | None = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a time series for teaching and testing segmentation.

    Parameters
    ----------
    regime : str, default="level"
        One of ``"level"``, ``"variance"``, ``"slope"``, ``"shape"``,
        ``"dependence"``, ``"recurrence"`` or ``"no_change"``.
    segment_lengths : sequence or 1-D array of int or None, default=None
        Positive lengths in time order. Supply three for ``"recurrence"``,
        one for ``"no_change"`` and two for the other regimes. The default
        is 128 time points per segment.
    n_channels : int, default=2
        Number of channels. Use 1 to generate a single column.
        ``"dependence"`` requires at least two channels.
    random_state : int, numpy.random.Generator or None, default=0
        An integer seeds a fresh generator. Pass a Generator to continue its
        random stream, or None to seed a fresh generator from system entropy.

    Returns
    -------
    X : numpy.ndarray of float64, shape (n_timepoints, n_channels)
        The generated series, with time along axis 0.
    y : numpy.ndarray of int, shape (n_timepoints,)
        The state at each time point. Labels are A-B (0, 1), A-B-A (0, 1, 0)
        for recurrence, or all 0 for no change. The cumulative lengths of all
        but the final segment give the change-point indices. Each index marks
        the first sample of the new segment.

    Notes
    -----
    The level regime shifts the mean by +4 in even-indexed channels and -4
    in odd-indexed channels. Recurrence restores the original zero means in
    the third segment. Variance changes the standard deviation from 0.5 to 2
    at zero mean. Slope has a continuous piecewise linear mean with slopes
    +0.05 and -0.05 per time step. Shape uses a unit-amplitude sine wave with
    periods 32 and 16, starting at phase zero in each segment. Short segments
    may show only part of a cycle. Level, recurrence, slope and shape add
    independent Gaussian noise with standard deviation 0.2.

    Dependence changes the correlation of the first two channels from +0.8
    to -0.8 while all channel marginals stay standard normal. Other channels
    are independent. No change uses independent standard normal samples
    throughout. In every regime, the labels follow the selected segment
    lengths independently of the noise realization.
    """
    if not isinstance(regime, str) or regime not in _STATES:
        raise ValueError(
            f"Unknown regime {regime!r}. Choose from {', '.join(_STATES)}."
        )
    states = _STATES[regime]
    n_channels = _positive_integer(n_channels, "n_channels")
    if regime == "dependence" and n_channels < 2:
        raise ValueError("The dependence regime requires at least two channels")

    if segment_lengths is None:
        lengths = (128,) * len(states)
    else:
        if not isinstance(segment_lengths, (Sequence, np.ndarray)):
            raise TypeError("segment_lengths must be a sequence of integers")
        if isinstance(segment_lengths, np.ndarray) and segment_lengths.ndim != 1:
            raise ValueError("segment_lengths must be one-dimensional")
        if len(segment_lengths) != len(states):
            raise ValueError(f"{regime!r} requires {len(states)} segment lengths")
        lengths = tuple(
            _positive_integer(length, "Each segment length")
            for length in segment_lengths
        )

    rng = np.random.default_rng(random_state)
    X = rng.standard_normal((sum(lengths), n_channels))
    boundary = lengths[0]

    if regime in ("level", "recurrence"):
        X *= 0.2
        middle = X[boundary : boundary + lengths[1]]
        middle[:, ::2] += 4
        middle[:, 1::2] -= 4
    elif regime == "variance":
        X[:boundary] *= 0.5
        X[boundary:] *= 2
    elif regime == "slope":
        time = np.arange(len(X))
        mean = 0.05 * (boundary - np.abs(time - boundary))
        X *= 0.2
        X += mean[:, None]
    elif regime == "shape":
        X *= 0.2
        X[:boundary] += np.sin(2 * np.pi * np.arange(boundary) / 32)[:, None]
        X[boundary:] += np.sin(2 * np.pi * np.arange(lengths[1]) / 16)[:, None]
    elif regime == "dependence":
        X[:, 1] *= 0.6
        X[:boundary, 1] += 0.8 * X[:boundary, 0]
        X[boundary:, 1] -= 0.8 * X[boundary:, 0]

    return X, np.repeat(states, lengths)
