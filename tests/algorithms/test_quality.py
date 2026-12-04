"""Detection quality on an easy series.

The contract tests of ``test_predict.py`` accept any well-formed output,
including no change point at all or a single state. The test of this module
asks for a minimal quality on the univariate series of the ``synthetic_data``
fixture (the 2-channel one for multivariate-only detectors): three Gaussian
segments, change points at 300 and 700 in 1000 points, means that differ by
2.4 to 6.5 standard deviations of the noise.

Each detector is built as in the generic suite (``ALGORITHM_OVERRIDES``),
with ``random_state=0`` when it takes a seed and defaults to ``None``.
Active offline detectors run with NumPy's global RNG seeded to 0, so
detectors without a seed parameter do not depend on earlier tests. The
previous RNG state is restored afterward, including on a quality failure.
Each detector runs in guided mode when it has one (the true count is passed
to the constructor, so what is tested is where the change points or states
fall), unsupervised otherwise.

- Change point detectors: F1 score of at least 0.75 with a margin of 50
  points (5 % of the series), that is both change points found with at most
  one spurious change point.
- State detectors: adjusted Rand index of at least 0.8.

Detectors below this bar are listed in :data:`KNOWN_FAILURES`, with what they
returned when the entry was written. Their test is an ``xfail``, strict for
deterministic detectors: once one is fixed, its test fails until its entry
is removed.

The test is marked ``slow``; ``pytest -m "not slow"`` leaves it out.
"""

from __future__ import annotations

import numpy as np
import pytest

from tsseg.algorithms.base_online import BaseOnlineSegmenter
from tsseg.metrics import AdjustedRandIndex, F1Score

from .conftest import apply_supervision, make_instance

#: Minimal F1 score of a change point detector (margin of 50 points).
MIN_F1 = 0.75
#: Minimal adjusted Rand index of a state detector.
MIN_ARI = 0.8
#: Margin of the F1 score, as a fraction of the series length.
F1_MARGIN = 0.05

#: Detectors from which no quality is expected.
NO_QUALITY_EXPECTED: dict[str, str] = {
    "RandomDetector": "random baseline",
}

#: Detectors that return at most one change point: they are scored on the
#: first 700 points of the series, which hold the change point at 300 only.
AT_MOST_ONE_CHANGE_POINT = {"AmocDetector"}

#: Detectors below the bar, with the reason: what they returned on the
#: series, in the mode and with the constructor arguments of this test.
KNOWN_FAILURES: dict[str, str] = {
    # --- change point detectors ----------------------------------------
    "ChangeFinderDetector": (
        "[144, 306] guided; [306] unsupervised: the AR model predicts the "
        "change at 700, which leaves no peak near it"
    ),
    "ChangeFinderOnlineDetector": (
        "[94, 139, 300] (online, no guided mode): two early alarms while the "
        "data-driven threshold rests on few scores, and no alarm near 700, as "
        "for ChangeFinderDetector"
    ),
    "ClaSSDetector": (
        "none (online, no guided mode; defaults): as for ClaspDetector, "
        "z-normalised windows of white noise hide mean shifts"
    ),
    "ClaspDetector": (
        "[167, 305] guided with the suite's window_size=10, [206, 637] with "
        "the default: z-normalised windows miss mean shifts in noise "
        "([273, 679] with distance='euclidean_distance')"
    ),
    "TrendFilteringDetector": (
        "unsupervised, default penalty=1.0: 83 kinks of the fitted slope, "
        "F1 0.05: a mean shift between two flat segments reads as a ramp of "
        "noise kinks that the l1 trend filter does not isolate (10 to 300 "
        "scattered kinks from penalty 10 to 300 on the easy series)"
    ),
    "NEWMADetector": (
        "none (online, no guided mode; defaults): the warm-up "
        "(2 * window_size = 500 points) covers the change at 300, whose "
        "excursion raises the adaptive threshold above the change at 700; "
        "[239, 304] with window_size=100 (an early alarm while the adaptive "
        "threshold starts from zero, and no alarm near 700)"
    ),
    "FLOSSDetector": (
        "none (online, no guided mode; defaults): as for FLUSSDetector, "
        "z-normalised windows of white noise hide mean shifts"
    ),
    "FLUSSDetector": (
        "[485, 739] guided; none unsupervised (threshold 0.5): on z-normalized "
        "windows of white noise the mean shifts do not show, the corrected arc "
        "curve stays above 0.95 ([293, 692] guided with normalize=False)"
    ),
    "MSSADetector": (
        "[302] (online, no guided mode; defaults, both variants): a mean "
        "shift keeps the constant subspace of the lagged vectors, so the "
        "distance rises only while the lagged window straddles the change; "
        "the shift at 700 (0.6, noise 0.1 to 0.25) does not reach the "
        "data-driven threshold"
    ),
    "ProphetDetector": (
        "[288, 308] guided; 14 change points unsupervised: the trend fits the "
        "shift at 300 as a ramp wider than tolerance (two change points), and "
        "the shift at 700 scores at the level of the noise"
    ),
    "TGLADDetector": (
        "unsupervised, with the suite's window_size=100, stride=50, "
        "epochs=100: F1 0.40 to 0.80 over eight torch seeds, change points at "
        "350-400 and 750-800, where batches of windows meet; [128, 256, 384] "
        "with the defaults, every window that has a score. On a univariate "
        "series the summary of a window is the precision of its min-max "
        "scaled channel: after 100 epochs it follows the training of each "
        "batch, after 2000 it varies from window to window by far more than "
        "threshold"
    ),
    # --- state detectors -----------------------------------------------
    "ClapDetector": (
        "ARI 0.26 (2 states) guided, ClaSP's change points [206, 637]: "
        "z-normalised windows miss mean shifts in noise (0.86, 3 states, with "
        "distance='euclidean_distance'); a single state unsupervised"
    ),
    "E2USDDetector": (
        "ARI 0.45 (3 states) guided; 0.42 (6 states) unsupervised: each window "
        "gets one state, 5 of the 15 windows of the default 256 points lie "
        "inside a single segment, and windows that straddle a change point are "
        "not embedded next to the segment that covers most of them (0.96 if "
        "they were; 0.83 to 0.95 guided with window_size=32, step=32; 0.90 to "
        "0.91 with the default when the segments are ten times longer)"
    ),
    "HidalgoDetector": (
        "multivariate series: ARI 0.01 (3 states) with the suite's n_iter=100; "
        "0.03 (4 states) with the default 1000: the segments are Gaussian "
        "clouds of the same intrinsic dimension (TwoNN estimate 2.0 to 2.2), "
        "and Hidalgo tells states apart by dimension only"
    ),
    "HMMDetector": "a single state (deprecated detector)",
    "LaplacianDetector": (
        "ARI 0.52 (3 states) guided: with frames of 128 points every 16 (55 "
        "frames), the last segment is split into two states and the middle "
        "one takes the first; 0.91 with window_size=64 and 0.97 with "
        "window_size=32, step=8 (the frame features are spectra, and a mean "
        "shift is one coefficient of 65)"
    ),
    "SNLDSDetector": (
        "ARI 0.04 (3 states) after the suite's 3 training steps. After the "
        "default 2000 (learning rate 1e-3, no schedules; 280 to 470 s on a "
        "loaded machine): 0.03 to 0.57 over seeds 0 to 4, and 0.43, 0.43, 0.40 "
        "over three runs with the default random_state, before the posterior "
        "sampling was made reproducible; 200 to 490 label changes for 2 true "
        "ones"
    ),
    "Time2StateDetector": (
        "ARI 0.22 (3 states) guided; 0.37 (4 states) unsupervised: each window "
        "gets one state, 5 of the 15 windows of the default 256 points lie "
        "inside a single segment, and windows that straddle a change point are "
        "not embedded next to the segment that covers most of them (0.96 if "
        "they were; 0.90 to 0.95 guided with window_size=32, step=32; 0.91 to "
        "0.92 with the default when the segments are ten times longer)"
    ),
}

#: Detectors whose output varies from run to run without the
#: ``non_deterministic`` tag (TS-CP2: T29); their ``xfail`` is not strict.
_UNDECLARED_NON_DETERMINISTIC = {"TSCP2Detector"}


@pytest.fixture(autouse=True)
def _isolated_numpy_rng(request):
    """Keep active offline quality cases independent of NumPy test order."""
    # Lazy detector imports can consume NumPy draws during fixture setup.
    state = np.random.get_state()
    restore = True
    try:
        name, _, _, instance = request.getfixturevalue("algorithm")
        if isinstance(instance, BaseOnlineSegmenter) or name in {
            "HMMDetector",
            "PatssDetector",
            "KCPDDetector",
        }:
            restore = False
        else:
            np.random.seed(0)
        yield
    finally:
        if restore:
            np.random.set_state(state)


def _quality(instance, result: np.ndarray, data: dict) -> tuple[str, float, float]:
    """Return ``(metric name, score, threshold)`` for one prediction."""
    y, n = data["y"], data["y"].shape[0]
    if instance.get_tag("returns_dense"):
        score = F1Score(margin=F1_MARGIN).compute(
            data["change_points"].tolist(), result.tolist(), n_timepoints=n
        )["score"]
        return "F1", score, MIN_F1
    score = AdjustedRandIndex().compute(y, result)["score"]
    return "ARI", score, MIN_ARI


def _series(name: str, instance, synthetic_data) -> dict:
    """The series a detector is scored on."""
    key = "univariate" if instance.get_tag("capability:univariate") else "multivariate"
    data = synthetic_data[key]
    if name not in AT_MOST_ONE_CHANGE_POINT:
        return data
    end = int(data["change_points"][1])
    return {
        "X": data["X"][:end],
        "y": data["y"][:end],
        "change_points": data["change_points"][:1],
    }


@pytest.mark.slow
def test_detects_the_easy_segmentation(algorithm, synthetic_data, request):
    """Each detector finds the three segments of the easy series."""
    name, cls, ovr, instance = algorithm
    if name in NO_QUALITY_EXPECTED:
        pytest.skip(NO_QUALITY_EXPECTED[name])
    if name in KNOWN_FAILURES:
        strict = name not in _UNDECLARED_NON_DETERMINISTIC and not instance.get_tag(
            "non_deterministic", raise_error=False, tag_value_default=False
        )
        request.applymarker(
            pytest.mark.xfail(
                reason=KNOWN_FAILURES[name], strict=strict, raises=AssertionError
            )
        )

    data = _series(name, instance, synthetic_data)
    detector = make_instance(cls, ovr)
    params = detector.get_params(deep=False)
    if "random_state" in params and params["random_state"] is None:
        detector.set_params(random_state=0)

    X, y = data["X"], data["y"]
    guided = ovr.semi_supervised or detector.get_tag(
        "capability:semi_supervised", raise_error=False, tag_value_default=False
    )
    if guided:
        apply_supervision(detector, y)
        result = np.asarray(detector.fit_predict(X, y))
    else:
        result = np.asarray(detector.fit_predict(X))

    metric, score, threshold = _quality(detector, result, data)
    found = (
        f"change points {result.tolist()}"
        if detector.get_tag("returns_dense")
        else f"states found: {np.unique(result).size}"
    )
    mode = "guided" if guided else "unsupervised"
    assert score >= threshold, (
        f"{name} ({mode}): {metric} = {score:.2f} < {threshold} on the easy "
        f"series ({found}; true change points {data['change_points'].tolist()})"
    )
