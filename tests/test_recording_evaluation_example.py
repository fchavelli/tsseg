# SPDX-License-Identifier: AGPL-3.0-only
"""Check the evaluation example's split, scoring and replay contracts."""

from collections import defaultdict

import numpy as np
import pytest

from examples import recording_evaluation as example


def test_selection_and_preprocessing_keep_groups_held_out(monkeypatch, capsys):
    recordings = example.make_recordings()
    development, test = example.split_recordings(recordings)
    dev_groups = {recording.group for recording in development}
    test_groups = {recording.group for recording in test}
    assert len(dev_groups) == 4
    assert len(test_groups) == 2
    assert dev_groups.isdisjoint(test_groups)

    group_by_array = {id(recording.X): recording.group for recording in recordings}
    fits = {}
    predictions = defaultdict(list)
    original_fit = example.fit_scaler
    original_predict = example.predict_offline

    def track_scaler(train):
        groups = {recording.group for recording in train}
        assert groups <= dev_groups
        scaler = original_fit(train)
        training_samples = np.concatenate([recording.X for recording in train])
        assert scaler.n_samples_seen_ == len(training_samples)
        np.testing.assert_allclose(scaler.mean_, training_samples.mean(axis=0))
        fits[scaler] = groups
        return scaler

    def track_prediction(X, scaler, factory):
        group = group_by_array[id(X)]
        assert group not in fits[scaler]
        change_points = original_predict(X, scaler, factory)
        if group in test_groups:
            assert fits[scaler] == dev_groups
        else:
            assert len(fits[scaler]) == len(dev_groups) - 1
        predictions[id(X)].append((factory, change_points))
        return change_points

    monkeypatch.setattr(example, "make_recordings", lambda: recordings)
    monkeypatch.setattr(example, "fit_scaler", track_scaler)
    monkeypatch.setattr(example, "predict_offline", track_prediction)
    example.main()

    for recording in development:
        assert {factory for factory, _ in predictions[id(recording.X)]} == set(
            example.CANDIDATES.values()
        )
    selected = set()
    for recording in test:
        (factory, _), (guided, change_points) = predictions[id(recording.X)]
        selected.add(factory)
        assert guided.keywords["n_cps"] == example.GUIDED_BUDGET
        assert len(change_points) == example.GUIDED_BUDGET
    assert len(selected) == 1 and selected <= set(example.CANDIDATES.values())
    assert capsys.readouterr().out.count("Held-out stream") == len(test)


def test_offline_scores_average_raters_with_different_missing_intervals():
    first = np.repeat([0, 1, -1, 1], [6, 6, 8, 10])
    second = np.repeat([-1, 0, 1, 0], [10, 6, 7, 7])
    recording = example.Recording(0, np.zeros((30, 1)), (first, second), ())
    # Predictions 16 and 6 are unscored for the first and second rater,
    # respectively. Their remaining predictions yield F1 of 2/3 and 1.
    assert example.offline_score(recording, np.array([6, 16, 23])) == pytest.approx(
        5 / 6
    )


def test_replay_uses_the_observed_prefix_and_preserves_alarm_times():
    X = np.repeat([0.0, 1.0], [30, 90])[:, None]
    cutoff = 60
    expected = example.replay_alarms(X[:cutoff])
    assert len(expected) == 1
    assert expected["position"][0] == 30
    assert 30 < expected["detection_time"][0] < cutoff

    changed_future = X.copy()
    changed_future[cutoff:] = -2.0
    for series in (X, changed_future):
        events = example.replay_alarms(series, block_size=17)
        np.testing.assert_array_equal(events, example.replay_alarms(series))
        np.testing.assert_array_equal(
            events[events["detection_time"] < cutoff], expected
        )
