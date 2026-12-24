# SPDX-License-Identifier: AGPL-3.0-only
"""Select and evaluate change point detectors on grouped synthetic recordings."""

from dataclasses import dataclass
from functools import partial

import numpy as np
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

from tsseg.algorithms import BinSegDetector, DynpDetector, FOCuSDetector, PeltDetector
from tsseg.algorithms.utils import extract_cps
from tsseg.metrics import F1Score, OnlineF1Score, scored_islands

CANDIDATES = {
    "PELT (penalty=2)": partial(PeltDetector, penalty=2.0, backend="python"),
    "PELT (penalty=8)": partial(PeltDetector, penalty=8.0, backend="python"),
    "Binary segmentation (penalty=8)": partial(
        BinSegDetector, penalty=8.0, backend="python"
    ),
}
GUIDED_BUDGET = 1  # The operator requests one candidate per recording for review.
NOISE_SD = 0.5  # Known for the synthetic instrument.


@dataclass(frozen=True)
class Recording:
    group: int
    X: np.ndarray
    raters: tuple[np.ndarray, ...]
    online_reference: tuple[int, ...]


def make_recordings():
    rng = np.random.default_rng(42)
    recordings = []
    for group in range(6):
        baseline = rng.normal(0.0, 1.5)
        for session in range(2):
            scenario = (group + session) % 3
            n = 150 + 10 * (2 * session + group // 3)
            changes = ((), (60,), (55, 100))[scenario]
            samples = np.arange(n)
            first = np.searchsorted(changes, samples, side="right")
            levels = baseline + np.array([0.0, 1.0, -0.5])[first]
            X = rng.normal(levels, NOISE_SD)[:, None]
            second = np.searchsorted([cp + 2 for cp in changes], samples, side="right")
            first[16:24] = -1
            second[96:108] = -1
            recordings.append(Recording(group, X, (first, second), changes))
    return recordings


def split_recordings(recordings):
    groups = [recording.group for recording in recordings]
    splitter = GroupShuffleSplit(n_splits=1, test_size=2, random_state=42)
    dev_ids, test_ids = next(splitter.split(recordings, groups=groups))
    return [recordings[i] for i in dev_ids], [recordings[i] for i in test_ids]


def fit_scaler(train):
    # Pool training samples for scaling only. Each recording is segmented apart.
    return StandardScaler().fit(np.concatenate([recording.X for recording in train]))


def predict_offline(X, scaler, make_detector):
    return make_detector().fit_predict(scaler.transform(X))


def offline_score(recording, change_points):
    metric = F1Score(margin=4)
    scores = [
        metric.compute(
            extract_cps(labels),
            change_points,
            n_timepoints=len(recording.X),
            scored_intervals=scored_islands(labels, unscored=[-1]),
        )["score"]
        for labels in recording.raters
    ]
    return float(np.mean(scores))


def select_detector(development):
    groups = [recording.group for recording in development]
    scores = {name: [] for name in CANDIDATES}
    for train_ids, val_ids in GroupKFold(n_splits=4).split(development, groups=groups):
        scaler = fit_scaler([development[i] for i in train_ids])
        for i in val_ids:
            recording = development[i]
            for name, factory in CANDIDATES.items():
                change_points = predict_offline(recording.X, scaler, factory)
                scores[name].append(offline_score(recording, change_points))
    means = {name: float(np.mean(values)) for name, values in scores.items()}
    return max(means, key=means.__getitem__), means


def replay_alarms(X, block_size=1):
    detector = FOCuSDetector(
        threshold=16.0, sigma=NOISE_SD, n_calibration=0, raise_after_change=False
    )
    for start in range(0, len(X), block_size):
        detector.update(X[start : start + block_size])
    return detector.events_


def main():
    development, test = split_recordings(make_recordings())
    selected, validation_scores = select_detector(development)
    print("Validation F1", validation_scores)
    print("Selected", selected)

    scaler = fit_scaler(development)
    guided = partial(DynpDetector, n_cps=GUIDED_BUDGET, backend="python")
    for name, factory in [(selected, CANDIDATES[selected]), ("Guided Dynp", guided)]:
        scores = [
            offline_score(recording, predict_offline(recording.X, scaler, factory))
            for recording in test
        ]
        print(f"Held-out F1 for {name} = {np.mean(scores):.3f}")

    metric = OnlineF1Score(max_delay=20)
    for i, recording in enumerate(test, start=1):
        events = replay_alarms(recording.X)
        result = metric.compute(
            recording.online_reference, events, n_timepoints=len(recording.X)
        )
        print(
            f"Held-out stream {i} | F1@20 = {result['score']:.3f}"
            f" | false alarms per 10,000 points = {result['false_alarms_per_10000']:.2f}"
            f" | mean delay = {result['mean_delay']:.1f} samples"
            f" | mean localization error = {result['mean_localization_error']:.1f} samples"
        )


if __name__ == "__main__":
    main()
