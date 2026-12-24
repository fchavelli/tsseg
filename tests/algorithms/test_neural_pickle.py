# SPDX-License-Identifier: AGPL-3.0-only
"""Fitted optional TensorFlow models must retain weights and predictions."""

import pickle

import numpy as np
import pytest


@pytest.mark.slow
@pytest.mark.parametrize("name", ["snlds", "tscp2"])
@pytest.mark.parametrize("protocol", [4, 5])
def test_fitted_neural_pickle_roundtrip(name, protocol):
    pytest.importorskip("tensorflow")
    x = np.random.default_rng(1).normal(size=(40, 2))
    x[20:] += 2
    if name == "snlds":
        pytest.importorskip("tf_keras")
        pytest.importorskip("tensorflow_probability")
        from tsseg.algorithms import SNLDSDetector

        detector = SNLDSDetector(
            n_states=2,
            hidden_dim=2,
            rnn_dim=4,
            n_train_steps=1,
            batch_size=1,
            train_window=12,
            random_state=0,
        )
        attribute = "_model"
    else:
        pytest.importorskip("tcn")
        from tsseg.algorithms import TSCP2Detector

        detector = TSCP2Detector(
            window_size=4,
            epochs=1,
            batch_size=8,
            nb_filters=2,
            dilations=(1,),
            nb_stacks=1,
            code_size=2,
            random_state=0,
        )
        attribute = "_encoder"
    detector.fit(x)
    original = getattr(detector, attribute)
    expected = detector.predict(x)
    # set_params does not refit: the fitted architecture and current public
    # parameters must survive independently, as standard estimator state does.
    changed_architecture = {"hidden_dim": 3} if name == "snlds" else {"nb_filters": 3}
    detector.set_params(**changed_architecture)
    restored = pickle.loads(pickle.dumps(detector, protocol=protocol))
    assert restored.get_params() == detector.get_params()
    assert getattr(detector, attribute) is original
    for actual, wanted in zip(
        getattr(restored, attribute).get_weights(), original.get_weights(), strict=True
    ):
        np.testing.assert_array_equal(actual, wanted)
    np.testing.assert_array_equal(restored.predict(x), expected)
    changed = x + 0.2
    np.testing.assert_array_equal(restored.predict(changed), detector.predict(changed))
    restored.fit(x)
    assert restored.is_fitted
