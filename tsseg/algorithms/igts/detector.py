# SPDX-License-Identifier: AGPL-3.0-only AND BSD-3-Clause
"""
Information Gain-based Temporal Segmenter.

Information Gain Temporal Segmentation (_IGTS) is a method for segmenting
multivariate time series based off reducing the entropy in each segment.

The amount of entropy lost by the segmentations made is called the Information
Gain (IG). The aim is to find the segmentations that have the maximum information
gain for any number of segmentations.
"""

import bisect
from collections.abc import Generator
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
import pandas as pd

from ..base import BaseSegmenter
from ..param_schema import Closed, Interval, ParamDef

__all__ = ["InformationGainDetector"]
__maintainer__ = []

#: Information gains closer than this are compared again without shortcuts.
_NEAR_TIE = 1e-10


def _augment_univariate(X: npt.ArrayLike) -> np.ndarray:
    """Augment a univariate series with its complement channel.

    Applies the data transformation from Section 4.4 of the IGTS paper:

    1. **Normalize** each channel so that values sum to 1 (Eq. 12).
    2. **Append the complement** ``max(c_i) - c_i`` for every channel,
       doubling the number of columns from *m* to *2m* (Eq. 13).

    For a univariate input this produces a bivariate series where one
    channel rises whenever the other falls, breaking the constant-entropy
    degeneracy that prevents information gain from detecting change points
    in single-channel data.

    Parameters
    ----------
    X : array_like, shape (n_timepoints, n_channels)
        Input time series.

    Returns
    -------
    X_aug : np.ndarray, shape (n_timepoints, 2 * n_channels)
        Augmented time series.

    References
    ----------
    Sadri, Amin, Yongli Ren, and Flora D. Salim.
    "Information gain-based metric for recognizing transitions in
    human activities.", Pervasive and Mobile Computing, 38, 92-109, (2017).
    """
    n_samples, n_channels = X.shape
    X_aug = np.empty((n_samples, 2 * n_channels), dtype=np.float64)

    for i in range(n_channels):
        c = X[:, i].astype(np.float64)
        c_min = c.min()
        c_shifted = c - c_min
        denom = c_shifted.sum()
        if denom == 0.0:
            c_norm = np.zeros_like(c)
        else:
            c_norm = c_shifted / denom
        X_aug[:, i] = c_norm
        X_aug[:, n_channels + i] = c_norm.max() - c_norm

    return X_aug


@dataclass
class ChangePointResult:
    k: int
    score: float
    change_points: list[int]


def entropy(X: npt.ArrayLike) -> float:
    """Shannons's entropy for time series.

    As defined by equations (3) and (4) from [1]_.

    Parameters
    ----------
    X: array_like
        Time series data as a 2D numpy array with sequence index along rows
        and value series in columns.

    Returns
    -------
    entropy: float
        Computed entropy.
    """
    if X.size == 0 or X.shape[0] == 0:
        return 0.0

    column_totals = np.sum(X, axis=0)
    overall_total = float(np.sum(column_totals))

    if overall_total <= 0.0:
        shifted = X - np.min(X, axis=0, keepdims=True)
        column_totals = np.sum(shifted, axis=0)
        overall_total = float(np.sum(column_totals))
        if overall_total <= 0.0:
            return 0.0
        X = shifted

    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.divide(np.sum(X, axis=0), overall_total, where=overall_total != 0.0)
    p = p[p > 0.0]
    if p.size == 0:
        return 0.0
    return -np.sum(p * np.log(p))


def _entropy_from_sums(channel_sums: np.ndarray) -> float:
    """Compute Shannon entropy from precomputed channel sums.

    This is the O(m) version using cumulative sums (Eq. 5-6 of [1]_).

    Parameters
    ----------
    channel_sums : np.ndarray, shape (n_channels,)
        Sum of each channel over the segment.

    Returns
    -------
    h : float
        Shannon entropy of the segment.
    """
    total = channel_sums.sum()
    if total <= 0.0:
        return 0.0
    p = channel_sums / total
    p = p[p > 0.0]
    if p.size == 0:
        return 0.0
    return -float(np.sum(p * np.log(p)))


def _weighted_entropies(sums: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """Length times entropy of many segments, as :func:`_entropy_from_sums`.

    Parameters
    ----------
    sums : np.ndarray, shape (n_segments, n_channels)
        Sum of each channel over each segment.
    lengths : np.ndarray, shape (n_segments,)
        Length of each segment.
    """
    total = sums.sum(axis=1)
    p = np.zeros_like(sums)
    np.divide(sums, total[:, None], out=p, where=total[:, None] > 0.0)
    logs = np.zeros_like(p)
    np.log(p, out=logs, where=p > 0.0)
    return -lengths * np.einsum("ij,ij->i", np.where(p > 0.0, p, 0.0), logs)


def generate_segments(X: npt.ArrayLike, change_points: list[int]) -> Generator:
    """Generate separate segments from time series based on change points.

    Parameters
    ----------
    X: array_like
        Time series data as a 2D numpy array with sequence index along rows
        and value series in columns.

    change_points: list of int
        Locations of change points as integer indexes. By convention change points
        include the identity segmentation, i.e. first and last index + 1 values.

    Yields
    ------
    segment: npt.ArrayLike
        A segments from the input time series between two consecutive change points
    """
    for start, end in zip(change_points[:-1], change_points[1:], strict=True):
        yield X[start:end, :]


def generate_segments_pandas(X: npt.ArrayLike, change_points: list) -> Generator:
    """Generate separate segments from time series based on change points.

    Parameters
    ----------
    X: array_like
        Time series data as a 2D numpy array with sequence index along rows
        and value series in columns.

    change_points: list of int
        Locations of change points as integer indexes. By convention change points
        include the identity segmentation, i.e. first and last index + 1 values.

    Yields
    ------
    segment: npt.ArrayLike
        A segments from the input time series between two consecutive change points
    """
    for interval in pd.IntervalIndex.from_breaks(sorted(change_points), closed="both"):
        yield X[interval.left : interval.right, :]


@dataclass
class _IGTS:
    """
    Information Gain based Temporal Segmentation (GTS).

    GTS is an unsupervised method for segmenting multivariate time series
    into non-overlapping segments by locating change points that for which
    the information gain is maximized.

    Information gain (IG) is defined as the amount of entropy lost by the segmentation.
    The aim is to find the segmentation that have the maximum information
    gain for a specified number of segments.

    GTS uses top-down search method to greedily find the next change point
    location that creates the maximum information gain. Once this is found, it
    repeats the process until it finds `k_max` splits of the time series, or
    until no candidate location is left.

    Uses cumulative sums (Eq. 5-6 of the IGTS paper) so that segment channel sums are
    computed in O(m) instead of O(mn).

    .. note::

       For univariate input the caller should augment the series with its
       complement channel via :func:`_augment_univariate` before calling
       :meth:`find_change_points`.  The wrapper
       :class:`InformationGainDetector` does this automatically.

    Parameters
    ----------
    k_max : int, default=10
        Maximum number of change points to find. The number of segments is thus k+1.
    step : int, default=5
        Step size, or stride for selecting candidate locations of change points.
        Fox example a `step=5` would produce candidates [0, 5, 10, ...]. Has the same
        meaning as `step` in `range` function.

    Notes
    -----
    Based on the work from Sadri et al. (2017).

    - alt. py implementation: https://github.com/cruiseresearchgroup/IGTS-python
    - MATLAB version: https://github.com/cruiseresearchgroup/IGTS-matlab
    - paper available at:
      https://www.sciencedirect.com/science/article/abs/pii/S1574119217300081
    """

    # init attributes
    k_max: int = 10
    step: int = 5

    # computed attributes
    intermediate_results_: list = field(init=False, default_factory=list)

    def identity(self, X: npt.ArrayLike) -> list[int]:
        """Return identity segmentation, i.e. terminal indexes of the data."""
        return sorted([0, X.shape[0]])

    def get_candidates(self, n_samples: int, change_points: list[int]) -> list[int]:
        """Generate candidate change points.

        Also exclude existing change points.

        Parameters
        ----------
        n_samples: int
            Length of the time series.
        change_points: list of ints
            Current set of change points, that will be used to exclude values
            from candidates.

        TODO: exclude points within a neighborhood of existing
        change points with neighborhood radius
        """
        return sorted(
            set(range(0, n_samples, self.step)).difference(set(change_points))
        )

    @staticmethod
    def information_gain_score(X: npt.ArrayLike, change_points: list[int]) -> float:
        """Calculate the information gain score.

        The formula is based on equation (2) from [1]_.

        Parameters
        ----------
        X: array_like
            Time series data as a 2D numpy array with sequence index along rows
            and value series in columns.

        change_points: list of ints
            Locations of change points as integer indexes. By convention change points
            include the identity segmentation, i.e. first and last index + 1 values.

        Returns
        -------
        information_gain: float
            Information gain score for the segmentation corresponding to the change
            points.
        """
        segment_entropies = [
            seg.shape[0] * entropy(seg) for seg in generate_segments(X, change_points)
        ]
        return entropy(X) - sum(segment_entropies) / X.shape[0]

    @staticmethod
    def _ig_from_cumsum(
        cumsum: np.ndarray,
        n_samples: int,
        h_total: float,
        change_points: list[int],
    ) -> float:
        """Compute information gain using precomputed cumulative sums.

        Implements Eq. 2 with the O(m) segment-sum trick of Eq. 5-6.

        Parameters
        ----------
        cumsum : np.ndarray, shape (n_samples + 1, n_channels)
            Cumulative sum with a leading row of zeros so that
            ``cumsum[t]`` = sum of X[0:t] along axis 0.
        n_samples : int
            Length of the time series.
        h_total : float
            Precomputed entropy of the whole series.
        change_points : list of int
            Sorted boundary indices including 0 and n_samples.

        Returns
        -------
        ig : float
        """
        weighted_h = 0.0
        for start, end in zip(change_points[:-1], change_points[1:], strict=True):
            seg_len = end - start
            if seg_len <= 0:
                continue
            seg_sums = cumsum[end] - cumsum[start]  # O(m)
            weighted_h += seg_len * _entropy_from_sums(seg_sums)
        return h_total - weighted_h / n_samples

    def find_change_points(self, X: npt.ArrayLike) -> list[int]:
        """Find change points.

        Using a top-down search method, iteratively identify at most
        `k_max` change points that increase the information gain score
        the most.

        Uses precomputed cumulative sums (Eq. 5-6), and computes the gain of a
        candidate from the only segment it splits, so that a candidate costs O(m)
        and is computed again only when its segment is split. The candidates
        within rounding of the best gain are then compared with
        :meth:`_ig_from_cumsum`, whose rounding settles near ties.

        Parameters
        ----------
        X: array_like
            Time series data as a 2D numpy array with sequence index along rows
            and value series in columns.

        Returns
        -------
        change_points: list of ints
            Locations of change points as integer indexes. By convention change points
            include the identity segmentation, i.e. first and last index + 1 values.
        """
        n_samples, n_series = X.shape
        self.intermediate_results_ = []

        # Precompute cumulative sums — Eq. 5-6.  cumsum[t] = sum(X[0:t]).
        cumsum = np.zeros((n_samples + 1, n_series), dtype=np.float64)
        np.cumsum(X, axis=0, out=cumsum[1:])

        # Precompute total entropy once.
        total_sums = cumsum[n_samples]  # = cumsum[-1]
        h_total = _entropy_from_sums(total_sums)

        # by convention initialize with the identity segmentation
        current_change_points = self.identity(X)

        candidates = np.arange(0, n_samples, self.step)
        is_change = np.zeros(candidates.size, dtype=bool)
        is_change[0] = True  # the boundary 0
        # decrease of the summed length times entropy when a candidate splits
        # the segment it lies in
        gains = np.full(candidates.size, -np.inf)
        to_update = [(0, n_samples)]

        for k in range(self.k_max):
            for start, end in to_update:
                inside = slice(
                    np.searchsorted(candidates, start, side="right"),
                    np.searchsorted(candidates, end, side="left"),
                )
                points = candidates[inside]
                left = cumsum[points] - cumsum[start]
                right = cumsum[end] - cumsum[points]
                whole = (end - start) * _entropy_from_sums(cumsum[end] - cumsum[start])
                gains[inside] = (
                    whole
                    - _weighted_entropies(left, points - start)
                    - _weighted_entropies(right, end - points)
                )

            best_candidate = -1
            ig_max = -1.0
            # find a point which maximizes score
            if not is_change.all():
                close = gains >= gains.max() - _NEAR_TIE * n_samples
                for candidate in candidates[close & ~is_change].tolist():
                    try_change_points = sorted([*current_change_points, candidate])
                    ig = self._ig_from_cumsum(
                        cumsum, n_samples, h_total, try_change_points
                    )
                    if ig > ig_max:
                        ig_max = ig
                        best_candidate = candidate

            if best_candidate < 0:
                # every position of the candidate grid is already a change
                # point: fewer than k_max change points can be placed
                break

            position = bisect.bisect(current_change_points, best_candidate)
            to_update = [
                (current_change_points[position - 1], best_candidate),
                (best_candidate, current_change_points[position]),
            ]
            current_change_points.insert(position, best_candidate)
            is_change[best_candidate // self.step] = True
            gains[best_candidate // self.step] = -np.inf
            self.intermediate_results_.append(
                ChangePointResult(
                    k=k, score=ig_max, change_points=current_change_points.copy()
                )
            )

        return current_change_points


class InformationGainDetector(BaseSegmenter):
    """Information Gain based Temporal Segmentation (IGTS) Estimator.

    IGTS is an unsupervised method for segmenting time series into
    non-overlapping segments by locating change points that maximise the
    information gain.

    Information gain (IG) is defined as the amount of entropy lost by the
    segmentation.  The aim is to find the segmentation that has the maximum
    information gain for a specified number of segments.

    IGTS uses a top-down search to greedily find the next change point that
    creates the maximum information gain.  Once found, the process repeats
    until ``k_max`` splits have been made, or until every candidate position
    (the multiples of ``step``) is already a change point, in which case fewer
    than ``k_max`` change points are returned. The default budget is 10 change
    points; the count is not estimated automatically. There is no stopping
    test for a small or zero information gain, so even a constant series
    receives ``k_max`` splits when enough candidates exist.

    For both **univariate and multivariate** input, every channel is
    automatically normalised and augmented with its complement (Eq. 12-13
    of [1]_). This lets entropy vary across segments for a univariate input;
    callers do not need to augment the input themselves.

    Parameters
    ----------
    k_max : int, default=10
        Maximum number of change points to find, hence at most ``k_max + 1``
        segments. ``0`` returns no change point.
    step : int, default=5
        Step size, or stride for selecting candidate locations of change points.
        Candidates are the positive multiples of ``step`` below the series
        length. This controls the grid, not an automatic change-point count.
    axis : int, default=0
        Time axis: rows with ``0``, columns with ``1``.

    Attributes
    ----------
    intermediate_results_ : list of ``ChangePointResult``
        One entry per change point added, in the order of the search: ``k``
        (0 for the first change point), the information gain ``score`` and the
        ``change_points`` found so far, with the boundaries 0 and ``n``.

    Notes
    -----
    Based on the work from [1]_.
    - alt. py implementation: https://github.com/cruiseresearchgroup/IGTS-python
    - MATLAB version: https://github.com/cruiseresearchgroup/IGTS-matlab

    References
    ----------
    .. [1] Sadri, Amin, Yongli Ren, and Flora D. Salim.
       "Information gain-based metric for recognizing transitions in human activities.",
       Pervasive and Mobile Computing, 38, 92-109, (2017).
       https://www.sciencedirect.com/science/article/abs/pii/S1574119217300081

    Examples
    --------
    >>> import numpy as np
    >>> from tsseg.algorithms import InformationGainDetector
    >>> rng = np.random.default_rng(0)
    >>> X = np.concatenate([rng.normal(0, 1, (100, 2)), rng.normal(5, 1, (100, 2))])
    >>> X = np.concatenate([X, rng.normal(0, 1, (100, 2)) + [5, -5]])
    >>> igts = InformationGainDetector(k_max=2, step=5)
    >>> igts.fit_predict(X)
    array([100, 200])
    """

    _tags = {
        "capability:univariate": True,
        "capability:multivariate": True,
        "returns_dense": True,
        "fit_is_empty": False,
        "detector_type": "change_point_detection",
        "capability:unsupervised": True,
        "capability:semi_supervised": True,
    }

    _parameter_schema = {
        "k_max": ParamDef(
            constraint=Interval(int, 0, None, Closed.LEFT),
            description="Maximum number of change points to find.",
        ),
        "step": ParamDef(
            constraint=Interval(int, 1, None, Closed.LEFT),
            description="Stride for candidate change point locations.",
        ),
    }

    def __init__(
        self,
        *,
        k_max: int = 10,
        step: int = 5,
        axis: int = 0,
    ):
        self.k_max = k_max
        self.step = step
        self._igts = _IGTS(
            k_max=k_max,
            step=step,
        )
        self.n_segments = k_max + 1
        super().__init__(axis=axis)

    def _fit(self, X, y=None):
        """Fit the IGTS model."""
        return self

    def _predict(self, X, y=None) -> np.ndarray:
        """Perform segmentation.

        Parameters
        ----------
        X: np.ndarray
            2D time series shape (n_timepoints, n_channels).

        Returns
        -------
        np.ndarray
            Sorted indices of the change points, without 0 and ``n``.
        """
        # k_max=0 → no change points requested (e.g. guided mode on a
        # single-segment signal).  Return empty prediction immediately.
        if self.k_max == 0:
            self.intermediate_results_ = []
            return np.array([], dtype=int)

        # Apply normalise + complement augmentation (Section 4.4, Eq. 12-13)
        # to all data — required for univariate and handles positive
        # correlation in multivariate data.
        X_work = _augment_univariate(X)

        change_points_ = self._igts.find_change_points(X_work)
        self.intermediate_results_ = self._igts.intermediate_results_
        # Return sparse change point indices (exclude boundary 0 and N).
        cps = np.array(sorted(set(change_points_[1:-1])), dtype=int)
        return cps

    def __repr__(self) -> str:
        """Return a string representation of the estimator."""
        return self._igts.__repr__()

    @classmethod
    def _get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator.

        Parameters
        ----------
        parameter_set : str, default="default"
            Name of the set of test parameters to return, for use in tests. If no
            special parameters are defined for a value, will return `"default"` set.

        Returns
        -------
        params : dict or list of dict
        """
        return {"k_max": 2, "step": 1}
