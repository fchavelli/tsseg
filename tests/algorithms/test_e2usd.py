# SPDX-License-Identifier: AGPL-3.0-only
"""Behaviour of E2USDDetector not covered by the generic suite."""

import numpy as np
import pytest

pytest.importorskip("torch")

from tsseg.algorithms import E2USDDetector  # noqa: E402

SMALL = {
    "window_size": 32,
    "step": 16,
    "n_states": 2,
    "nb_steps": 2,
    "random_state": 0,
}


class _SplitClustering:
    """Stand-in for the DPGMM: the second half of the windows is state 1."""

    def fit(self, X):
        n_windows = len(X)
        return (np.arange(n_windows) >= n_windows // 2).astype(int)


def _two_regime_series(n_per=150, rng=0):
    rng = np.random.default_rng(rng)
    return np.concatenate([rng.normal(0.0, 0.3, n_per), rng.normal(2.0, 0.3, n_per)])


def test_fit_predict_writes_nothing_to_stdout(capsys):
    labels = E2USDDetector(**SMALL).fit_predict(_two_regime_series())
    assert labels.shape == (300,)
    assert capsys.readouterr().out == ""


def test_predict_writes_nothing_to_stdout(capsys):
    detector = E2USDDetector(**SMALL).fit(_two_regime_series())
    capsys.readouterr()
    detector.predict(_two_regime_series(rng=1))
    assert capsys.readouterr().out == ""


@pytest.mark.slow
@pytest.mark.parametrize(
    ("n_timepoints", "step"),
    [(300, 20), (292, 20), (300, 30), (301, 3)],
    ids=["tail-8", "no-tail", "tail-28", "tail-2"],
)
def test_points_after_the_last_window_take_its_label(n_timepoints, step):
    window_size = SMALL["window_size"]
    X = _two_regime_series(n_per=151)[:n_timepoints]
    detector = E2USDDetector(**{**SMALL, "step": step}).fit(X)
    detector.clustering_ = _SplitClustering()

    labels = detector.predict(X)

    n_windows = (n_timepoints - window_size) // step + 1
    covered = (n_windows - 1) * step + window_size
    assert covered == n_timepoints - (n_timepoints - window_size) % step
    assert labels.shape == (n_timepoints,)
    assert labels[0] == 0
    # The last window, labelled 1, alone covers the last covered point.
    assert labels[covered - 1] == 1
    # The points that no window covers extend the vote of the last window.
    np.testing.assert_array_equal(labels[covered:], 1)


@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({"window_size": 33}, "window_size must be even"),
        ({"kernel_size": 33}, "kernel_size"),
        ({"window_size": 128, "step": 32, "kernel_size": 65}, "kernel_size"),
    ],
    ids=["odd-window", "kernel-above-window", "kernel-above-64"],
)
def test_fit_refuses_parameters_the_encoder_cannot_run(params, message):
    # An odd window used to pass fit and fail in predict, after the training;
    # a kernel longer than the filtered window used to fail in fit with a
    # RuntimeError from torch.
    detector = E2USDDetector(**{**SMALL, **params})

    with pytest.raises(ValueError, match=message):
        detector.fit(_two_regime_series())


@pytest.mark.parametrize(
    "params",
    [
        {"window_size": 4, "step": 2, "kernel_size": 4},
        {"kernel_size": 1},
        {"kernel_size": 32},
        {"window_size": 128, "step": 32, "kernel_size": 64},
    ],
    ids=["window-4", "kernel-1", "kernel-equal-to-window", "kernel-64"],
)
def test_schema_accepts_parameters_the_encoder_can_run(params):
    from tsseg.algorithms.param_schema import validate_params

    detector = E2USDDetector(**{**SMALL, **params})

    assert validate_params(detector, {"n_samples": 300, "n_channels": 1}) == []


@pytest.mark.parametrize(
    "value", [0.0, 0.1], ids=["zero-variance", "rounding-variance"]
)
def test_a_constant_series_is_one_state(value):
    # np.full(300, 0.0) has a variance of exactly 0: the z-normalisation
    # divided by zero and the DPGMM refused the NaN. np.full(300, 0.1) has a
    # variance of a few ulps and was already labelled as one state.
    X = np.full(300, value)

    labels = E2USDDetector(**SMALL).fit_predict(X)

    np.testing.assert_array_equal(labels, np.zeros(300, dtype=int))


def test_predict_labels_a_constant_series_as_one_state():
    detector = E2USDDetector(**SMALL).fit(_two_regime_series())

    labels = detector.predict(np.zeros(300))

    np.testing.assert_array_equal(labels, np.zeros(300, dtype=int))
