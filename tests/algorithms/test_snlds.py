# SPDX-License-Identifier: AGPL-3.0-only
"""Packaging and behavioural tests of SNLDSDetector."""

import ast
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import tsseg.algorithms.snlds as snlds_pkg
from tsseg.algorithms import SNLDSDetector
from tsseg.algorithms._dependencies import missing_dependencies

VENDOR = Path(snlds_pkg.__file__).parent / "vendor"


@pytest.mark.slow
def test_import_does_not_load_tensorflow():
    """Importing and constructing the detector does not load TensorFlow.

    Without the TensorFlow stack the detector still imports; construction then
    raises ``ModuleNotFoundError``, which names the ``snlds`` extra.
    """
    code = (
        "import sys\n"
        "from tsseg.algorithms import SNLDSDetector\n"
        "try:\n"
        "    SNLDSDetector(n_states=2)\n"
        "except ModuleNotFoundError as error:\n"
        "    print(error)\n"
        "else:\n"
        "    print('constructed')\n"
        "print('tensorflow' in sys.modules)\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    constructed, loaded = out.stdout.strip().splitlines()
    if missing_dependencies(SNLDSDetector.get_class_tag("python_dependencies")):
        assert 'pip install "tsseg[snlds]"' in constructed
    else:
        assert constructed == "constructed"
    assert loaded == "False"


def test_vendored_code_is_self_contained():
    """No absolute ``snlds`` import: the code must not depend on ``sys.path``."""
    for path in VENDOR.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom) and node.level == 0:
                assert not (node.module or "").startswith("snlds"), path.name
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
                assert not any(n.startswith("snlds") for n in names), path.name
    assert "Apache License" in (VENDOR / "LICENSE").read_text()


@pytest.mark.slow
@pytest.mark.parametrize("n_states", [2, 3])
def test_labels_follow_n_states(n_states):
    pytest.importorskip("tensorflow")
    pytest.importorskip("tensorflow_probability")
    pytest.importorskip("tf_keras")
    from tsseg.algorithms import SNLDSDetector

    rng = np.random.default_rng(0)
    X = np.concatenate([rng.normal(0, 1, (100, 2)), rng.normal(4, 1, (100, 2))])
    labels = SNLDSDetector(
        n_states=n_states, n_train_steps=3, random_state=0
    ).fit_predict(X)
    assert labels.shape == (200,)
    assert labels.dtype == np.int64
    assert labels.min() >= 0 and labels.max() < n_states


def _tf_stack():
    pytest.importorskip("tensorflow")
    pytest.importorskip("tensorflow_probability")
    pytest.importorskip("tf_keras")


def test_schedules_follow_the_paper_scaled():
    """Reacher schedule of the paper (300,000 steps) scaled to n_train_steps."""
    _tf_stack()
    from tsseg.algorithms import SNLDSDetector

    temperature, xent = SNLDSDetector(
        n_train_steps=600, use_temperature_annealing=True, use_cross_entropy_reg=True
    )._get_schedules()
    # weight: constant until 600 / 6 = 100, then x0.975 per 600 / 600 = 1 step
    assert float(xent(0)) == pytest.approx(1000.0)
    assert float(xent(100)) == pytest.approx(1000.0)
    assert float(xent(110)) == pytest.approx(1000.0 * 0.975**10, rel=1e-5)
    assert float(xent(599)) == pytest.approx(1000.0 * 0.975**499, rel=1e-4)
    # temperature: constant until 600 / 3 = 200, then decays down to 1
    assert float(temperature(199)) == pytest.approx(1000.0)
    assert float(temperature(210)) == pytest.approx(1000.0 * 0.975**10, rel=1e-5)
    assert float(temperature(599)) == pytest.approx(1.0)


def test_schedules_switched_off():
    _tf_stack()
    from tsseg.algorithms import SNLDSDetector

    temperature, xent = SNLDSDetector(
        n_train_steps=600, use_temperature_annealing=False, use_cross_entropy_reg=False
    )._get_schedules()
    assert float(temperature(0)) == 1.0 and float(xent(0)) == 0.0


def test_default_training_regime_is_the_bouncing_ball_one():
    """Defaults: learning rate 1e-3, no temperature annealing, no regulariser.

    The paper trains its bouncing ball model this way; compressed into the
    default 2,000 steps, the Reacher schedules keep the transitions near uniform
    and the labels switch hundreds of times.
    """
    _tf_stack()
    from tsseg.algorithms import SNLDSDetector

    detector = SNLDSDetector()
    assert detector.learning_rate == 1e-3
    assert detector.n_train_steps == 2000
    temperature, xent = detector._get_schedules()
    for step in (0, 500, 1999):
        assert float(temperature(step)) == 1.0
        assert float(xent(step)) == 0.0


@pytest.mark.slow
def test_window_training_and_seeded_predict():
    _tf_stack()
    from tsseg.algorithms import SNLDSDetector

    rng = np.random.default_rng(1)
    X = np.concatenate([rng.normal(0, 1, (300, 2)), rng.normal(4, 1, (300, 2))])
    det = SNLDSDetector(
        n_states=2, n_train_steps=3, train_window=64, batch_size=4, random_state=0
    ).fit(X)
    a, b = det.predict(X), det.predict(X)
    assert a.shape == (600,)
    np.testing.assert_array_equal(a, b)


def _seeded_fit(X):
    return SNLDSDetector(
        n_states=2, n_train_steps=20, train_window=64, batch_size=4, random_state=0
    ).fit(X)


@pytest.mark.slow
def test_same_random_state_gives_the_same_fit():
    """Two fits with one ``random_state`` give the same weights and labels.

    The inference network samples z[t] inside a ``tf.while_loop`` that runs up
    to ten iterations in parallel. The Gaussian noise of a step does not depend
    on z[t-1], so with one stateful seed the iterations took their draws in a
    variable order, and two fits (or two predictions) differed.
    """
    _tf_stack()
    rng = np.random.default_rng(4)
    X = np.concatenate([rng.normal(0, 1, (200, 2)), rng.normal(3, 1, (200, 2))])
    first, second = _seeded_fit(X), _seeded_fit(X)
    for u, v in zip(
        first._model.trainable_variables,
        second._model.trainable_variables,
        strict=True,
    ):
        np.testing.assert_array_equal(u.numpy(), v.numpy())
    np.testing.assert_array_equal(first.predict(X), second.predict(X))


def test_non_deterministic_only_without_random_state():
    _tf_stack()
    assert SNLDSDetector().get_tag("non_deterministic") is False
    assert SNLDSDetector(random_state=0).get_tag("non_deterministic") is False
    assert SNLDSDetector(random_state=None).get_tag("non_deterministic") is True


def _fit_weights(seed_of_python_random):
    """Weights after one training step, with Python's ``random`` seeded first.

    The model creates its variables on its first call, inside the training
    step, so the initial weights are read after one step.
    """
    import random

    rng = np.random.default_rng(2)
    X = np.concatenate([rng.normal(0, 1, (100, 1)), rng.normal(3, 1, (100, 1))])
    random.seed(seed_of_python_random)
    det = SNLDSDetector(
        n_states=2,
        n_train_steps=1,
        train_window=64,
        batch_size=2,
        random_state=0,
    ).fit(X)
    return [v.numpy() for v in det._model.trainable_variables]


@pytest.mark.slow
def test_random_state_fixes_the_initial_weights():
    """Same ``random_state``, same model, whatever the state of ``random``.

    Keras 3 draws the seed of an initializer built without one from Python's
    ``random`` module: unless the detector seeds it, two fits with the same
    ``random_state`` start from different weights.
    """
    _tf_stack()
    a, b = _fit_weights(1), _fit_weights(2)
    assert len(a) == len(b)
    for u, v in zip(a, b, strict=True):
        np.testing.assert_array_equal(u, v)


@pytest.mark.slow
def test_fit_leaves_the_python_random_stream_alone():
    """Seeding the initial weights does not reseed the caller's ``random``."""
    _tf_stack()
    import random

    random.seed(3)
    expected = random.random()
    random.seed(3)
    X = np.random.default_rng(2).normal(0, 1, (100, 1))
    SNLDSDetector(
        n_states=2, n_train_steps=1, train_window=64, batch_size=2, random_state=0
    ).fit(X)
    assert random.random() == expected


@pytest.mark.slow
@pytest.mark.parametrize("axis", [0, 1])
def test_predict_refuses_missing_fitted_channels(axis):
    _tf_stack()
    X = np.random.default_rng(0).normal(size=(24, 2))
    detector = SNLDSDetector(
        n_states=2,
        hidden_dim=2,
        rnn_dim=2,
        n_train_steps=1,
        train_window=8,
        batch_size=1,
        random_state=0,
        axis=axis,
    ).fit(X if axis == 0 else X.T)

    oriented_X = X if axis == 0 else X.T
    expected = detector.predict(oriented_X)

    # One channel used to broadcast against both fitted normalization vectors,
    # silently supplying two synthetic channels to the trained model. Cover
    # both vector and matrix representations of a univariate series.
    column = X[:, :1] if axis == 0 else X[:, :1].T
    for missing_channel_X in (X[:, 0], column):
        with pytest.raises(ValueError, match="X has 1 channels.*fitted on 2"):
            detector.predict(missing_channel_X)

    extra_channel_X = np.column_stack([X, X[:, 0]])
    with pytest.raises(ValueError, match="X has 3 channels.*fitted on 2"):
        detector.predict(extra_channel_X if axis == 0 else extra_channel_X.T)

    # Valid predictions still use the fitted model, including new lengths,
    # after refusing an incompatible input.
    np.testing.assert_array_equal(detector.predict(oriented_X), expected)
    shorter_X = X[:12] if axis == 0 else X[:12].T
    assert detector.predict(shorter_X).shape == (12,)
