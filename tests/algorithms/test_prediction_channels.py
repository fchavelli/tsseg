# SPDX-License-Identifier: AGPL-3.0-only
"""Channel validation for detectors that reuse a trained window encoder."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tsseg.algorithms import E2USDDetector, Time2StateDetector  # noqa: E402

SMALL = {
    "window_size": 16,
    "step": 8,
    "nb_steps": 1,
    "depth": 1,
    "out_channels": 4,
    "reduced_size": 4,
    "n_states": 2,
    "random_state": 0,
}


@pytest.fixture(autouse=True)
def _preserve_random_streams():
    numpy_state = np.random.get_state()
    torch_state = torch.random.get_rng_state()
    yield
    np.random.set_state(numpy_state)
    torch.random.set_rng_state(torch_state)


@pytest.mark.parametrize("detector_class", [Time2StateDetector, E2USDDetector])
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("channels", ["missing-column", "missing-1d", "extra"])
def test_predict_reports_channel_mismatches_without_changing_the_encoder(
    detector_class, axis, channels
):
    X = np.random.default_rng(9).normal(size=(96, 2))
    oriented_X = X if axis == 0 else X.T
    detector = detector_class(axis=axis, **SMALL).fit(oriented_X)
    prediction_state = np.random.get_state()
    expected = detector.predict(oriented_X)
    encoder = detector.encoder_
    clustering = detector.clustering_
    clustering_params = vars(clustering).copy()
    weights = {
        key: value.clone()
        for key, value in encoder.encoder.network.state_dict().items()
    }

    if channels == "extra":
        changed_X = np.column_stack([X, X[:, 0]])
        n_channels = 3
    else:
        changed_X = X[:, :1]
        n_channels = 1
    if channels == "missing-1d":
        changed_X = changed_X[:, 0]
    elif axis == 1:
        changed_X = changed_X.T

    with pytest.raises(
        ValueError,
        match=f"X has {n_channels} channels, but {detector_class.__name__} was fitted on 2",
    ):
        detector.predict(changed_X)

    assert detector.encoder_ is encoder
    assert detector.clustering_ is clustering
    assert vars(clustering) == clustering_params
    for key, value in encoder.encoder.network.state_dict().items():
        assert torch.equal(value, weights[key])
    # The DPGMM uses NumPy's global RNG; compare identical prediction draws.
    np.random.set_state(prediction_state)
    np.testing.assert_array_equal(detector.predict(oriented_X), expected)
    # A new prediction length still uses the two fitted channels.
    shorter_X = X[:80] if axis == 0 else X[:80].T
    assert detector.predict(shorter_X).shape == (80,)


@pytest.mark.parametrize("detector_class", [Time2StateDetector, E2USDDetector])
@pytest.mark.parametrize("axis", [0, 1])
def test_short_predictions_keep_the_zero_label_fallback(detector_class, axis):
    X = np.random.default_rng(9).normal(size=(96, 2))
    detector = detector_class(axis=axis, **SMALL).fit(X if axis == 0 else X.T)

    # These inputs do not reach the trained encoder, even with other channels.
    for n_channels in (1, 2, 3):
        short_X = np.ones((16, n_channels))
        labels = detector.predict(short_X if axis == 0 else short_X.T)
        np.testing.assert_array_equal(labels, np.zeros(16, dtype=int))


@pytest.mark.parametrize("detector_class", [Time2StateDetector, E2USDDetector])
@pytest.mark.parametrize("axis", [0, 1])
def test_refit_updates_the_encoder_channel_count(detector_class, axis):
    X = np.random.default_rng(9).normal(size=(96, 2))
    oriented_X = X if axis == 0 else X.T
    detector = detector_class(axis=axis, **SMALL).fit(oriented_X)
    first_encoder = detector.encoder_

    detector.fit(X[:, 0])

    assert detector.encoder_ is not first_encoder
    assert detector.predict(X[:, 0]).shape == (96,)
    with pytest.raises(ValueError, match="X has 2 channels.*fitted on 1"):
        detector.predict(oriented_X)
