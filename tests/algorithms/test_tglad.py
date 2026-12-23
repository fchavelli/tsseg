# SPDX-License-Identifier: AGPL-3.0-only
"""Tests of TGLADDetector: graph recovery, change of graph, predict on a new series."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from sklearn.covariance import graphical_lasso  # noqa: E402

from tsseg.algorithms import TGLADDetector  # noqa: E402
from tsseg.algorithms.tglad import _core  # noqa: E402
from tsseg.algorithms.tglad.detector import (  # noqa: E402
    _graph_summaries,
    _window_correlations,
    _window_starts,
)

WINDOWS = {"window_size": 100, "stride": 50}
# Ten times the default learning rate, to train in seconds.
FAST = {"learning_rate": 0.01, "epochs": 300}


def _correlated(*rhos: float) -> np.ndarray:
    """Two channels, 200 points per correlation coefficient in ``rhos``."""
    rng = np.random.default_rng(0)
    parts = []
    for rho in rhos:
        z = rng.normal(size=(200, 2))
        parts.append(np.c_[z[:, 0], rho * z[:, 0] + np.sqrt(1 - rho**2) * z[:, 1]])
    return np.concatenate(parts)


def _sparse_correlation() -> np.ndarray:
    """Sample correlation matrix of a Gaussian with a sparse precision matrix."""
    precision = np.eye(5)
    for i, j, value in ((0, 1, 0.4), (2, 3, -0.4), (3, 4, 0.3)):
        precision[i, j] = precision[j, i] = value
    x = np.random.default_rng(0).multivariate_normal(
        np.zeros(5), np.linalg.inv(precision), 400
    )
    return np.corrcoef(x.T)


# --- graph recovery ---------------------------------------------------------


class _Constant(torch.nn.Module):
    def __init__(self, value: float) -> None:
        super().__init__()
        self.value = value

    def forward(self, x):
        return torch.full((*x.shape[:-1], 1), self.value, dtype=x.dtype)


def test_constant_penalties_give_the_graphical_lasso():
    """With constant penalties, the unrolled updates solve the graphical lasso.

    The penalty also applies to the diagonal, which amounts to adding it to
    the diagonal of the matrix given to scikit-learn. ``Z`` equals ``Theta``
    only in the limit of a large quadratic penalty, hence the tolerance.
    """
    S = _sparse_correlation()
    rho, quadratic = 0.1, 100.0
    model = _core._GLAD(5000, torch.Generator().manual_seed(0))
    model.rho = _Constant(rho / quadratic)
    model.penalty = _Constant(quadratic)
    with torch.no_grad():
        theta = model(torch.from_numpy(S)[None])[0][0].numpy()
    _, expected = graphical_lasso(
        S + rho * np.eye(5), alpha=rho, tol=1e-10, enet_tol=1e-10, max_iter=1000
    )
    assert (expected == 0).any()
    np.testing.assert_allclose(theta, expected, atol=2e-3)


def test_theta_update_is_the_minimum_and_its_gradient_is_exact():
    generator = torch.Generator().manual_seed(0)
    Y = torch.randn(3, 4, 4, dtype=torch.float64, generator=generator)
    Y = (Y + Y.mT) / 2
    # repeated eigenvalues, where the gradient of eigh is not defined
    Y[1] = 2 * torch.eye(4)
    Y[2] = torch.diag(torch.tensor([1.0, 1.0, -3.0, -3.0]))
    c = torch.tensor([5.0, 8.0, 100.0], dtype=torch.float64)

    theta, log_det = _core._ThetaUpdate.apply(Y, c)
    # stationarity of the subproblem in Theta: Theta^2 + Y Theta = c / 4 I
    expected = (c / 4)[:, None, None] * torch.eye(4, dtype=torch.float64)
    torch.testing.assert_close(theta @ theta + Y @ theta, expected)
    assert (torch.linalg.eigvalsh(theta) > 0).all()
    torch.testing.assert_close(log_det, torch.logdet(theta))

    def update(Y, c):
        return _core._ThetaUpdate.apply((Y + Y.mT) / 2, c)

    assert torch.autograd.gradcheck(update, (Y.requires_grad_(), c.requires_grad_()))


def test_training_reaches_the_minimum_of_the_loss():
    """The minimum of -log det Theta + <S, Theta> is the inverse of S."""
    S = _sparse_correlation()[None]
    trained = _core.recover_precisions(S, n_iterations=5, seed=0, **FAST)
    np.testing.assert_allclose(trained, np.linalg.inv(S), atol=0.05)


def test_a_failed_recovery_raises():
    S = _sparse_correlation()[None]
    S[0, 0, 0] = np.nan
    with pytest.raises(FloatingPointError, match="graph recovery diverged"):
        _core.recover_precisions(
            S, epochs=2, learning_rate=0.001, n_iterations=5, seed=0
        )


def test_random_state_seeds_the_training_and_only_it():
    x = _correlated(0.9, -0.9)
    options = {**WINDOWS, "epochs": 20}
    state = torch.get_rng_state()
    scores = TGLADDetector(**options).fit(x).change_scores_
    assert torch.equal(torch.get_rng_state(), state)
    again = TGLADDetector(random_state=0, **options).fit(x).change_scores_
    np.testing.assert_array_equal(scores, again)
    other = TGLADDetector(random_state=1, **options).fit(x).change_scores_
    assert not np.array_equal(scores, other)


# --- windows and scores -----------------------------------------------------


def test_last_window_ends_with_the_series():
    np.testing.assert_array_equal(_window_starts(317, 100, 100), [0, 100, 200, 217])
    np.testing.assert_array_equal(_window_starts(300, 100, 100), [0, 100, 200])
    np.testing.assert_array_equal(_window_starts(100, 100, 100), [0])


def test_correlations_of_constant_and_collinear_channels():
    x = np.random.default_rng(0).normal(size=(200, 3))
    x[:100, 1] = 0.1
    x[:, 2] = 1e200 * x[:, 0]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        S = _window_correlations(x, np.array([0, 100]), 100, 0.1)
    # the constant channel has no edge; the smallest eigenvalue is 0.1
    np.testing.assert_allclose(S[0], [[1.1, 0, 1], [0, 1.1, 0], [1, 0, 1.1]])
    np.testing.assert_allclose(np.linalg.eigvalsh(S)[:, 0], 0.1)


def test_summary_is_the_sum_of_partial_correlations():
    """Against the correlation of the residuals of two regressions."""
    x = np.random.default_rng(0).normal(size=(500, 3)) @ [
        [1, 1, 0],
        [0, 1, 1],
        [0, 0, 1],
    ]
    x = x - x.mean(axis=0)
    expected = 0.0
    for p, q, r in ((0, 1, 2), (0, 2, 1), (1, 2, 0)):
        residuals = [
            x[:, i] - x[:, r] * (x[:, i] @ x[:, r]) / (x[:, r] @ x[:, r])
            for i in (p, q)
        ]
        expected += np.corrcoef(*residuals)[0, 1]
    summary = _graph_summaries(np.linalg.inv(np.cov(x.T))[None])
    np.testing.assert_allclose(summary, [expected])


def test_change_of_graph_is_detected_at_the_transitions():
    detector = TGLADDetector(**WINDOWS, **FAST).fit(_correlated(0.9, -0.9))
    # the windows over the transition start at 100 + 50 k: the score is high
    # where the sum of partial correlations starts and stops falling
    assert set(detector.change_points_) <= {100, 150, 200}
    assert len(detector.change_points_)
    stationary = TGLADDetector(**WINDOWS, **FAST).fit(_correlated(0.9, 0.9))
    assert len(stationary.change_points_) == 0
    assert stationary.change_scores_.max() < detector.change_scores_.max() / 5


def test_unit_and_offset_of_a_channel_do_not_matter():
    x = _correlated(0.9, -0.9)
    options = {**WINDOWS, "epochs": 20}
    scores = TGLADDetector(**options).fit(x).change_scores_
    rescaled = TGLADDetector(**options).fit(x * [1e4, 1e-3] + [5, -2]).change_scores_
    np.testing.assert_allclose(rescaled, scores, atol=1e-8)


def test_univariate_summary_is_the_precision_of_the_scaled_window():
    x = np.random.default_rng(0).normal(size=300)
    x[200:] = 3.0
    detector = TGLADDetector(window_size=100, stride=100).fit(x)
    scaled = [(w - w.min()) / np.ptp(w) for w in (x[:100], x[100:200])]
    summaries = [1 / scaled[0].var(), 1 / scaled[1].var(), 1 / detector.eval_offset]
    expected = [0, abs(summaries[0] - 2 * summaries[1] + summaries[2]), 0]
    np.testing.assert_allclose(detector.change_scores_, expected)


# --- training settings ------------------------------------------------------


@pytest.fixture
def solver_calls(monkeypatch):
    """Replace the solver by the inverse of the matrices, and record its calls.

    Deterministic and fast, and the change points still follow the changes of
    correlation of the series. Returns one dict per fit: the arguments, and the
    matrices under ``"S"``.
    """
    calls: list[dict] = []

    def inverse(S, **kwargs):
        calls.append({"S": S, **kwargs})
        return np.linalg.inv(S)

    monkeypatch.setattr(_core, "recover_precisions", inverse)
    return calls


def _series() -> np.ndarray:
    return np.random.default_rng(0).normal(size=(400, 2))


def test_default_training_settings(solver_calls):
    TGLADDetector(**WINDOWS).fit(_series())
    assert [len(call.pop("S")) for call in solver_calls] == [7]
    assert solver_calls[0] == {
        "epochs": 2000,
        "learning_rate": 0.001,
        "n_iterations": 5,
        "seed": 0,
        "batch_size": 8,
        "verbose": False,
    }


def test_settings_reach_the_solver(solver_calls):
    TGLADDetector(batch_size=2, epochs=100, random_state=3, **WINDOWS).fit(_series())
    (call,) = solver_calls
    assert len(call["S"]) == 7
    assert (call["batch_size"], call["epochs"], call["seed"]) == (2, 100, 3)


@pytest.mark.parametrize("max_entries", [1, 60, 2**18])
def test_batches_trained_side_by_side_are_independent(monkeypatch, max_entries):
    """Each batch gives what a model trained on it alone gives."""
    monkeypatch.setattr(_core, "_MAX_ENTRIES", max_entries)
    x = np.random.default_rng(1).normal(size=(7, 30, 3)) * [1.0, 2.0, 0.5]
    S = np.stack([np.cov(window, rowvar=False) for window in x])
    options = {"epochs": 30, "learning_rate": 0.01, "n_iterations": 4, "seed": 2}
    alone = [_core.recover_precisions(S[i : i + 3], **options) for i in (0, 3, 6)]
    together = _core.recover_precisions(S, batch_size=3, **options)
    np.testing.assert_allclose(together, np.concatenate(alone), rtol=1e-9)


@pytest.mark.parametrize("epochs", [5, 20])
@pytest.mark.parametrize("verbose", [False, True])
def test_verbose_prints_the_loss(epochs, verbose, capsys):
    detector = TGLADDetector(epochs=epochs, verbose=verbose, **WINDOWS).fit(_series())
    assert detector.change_scores_.shape == (7,)
    out = capsys.readouterr().out
    if verbose:
        assert f"epoch 0/{epochs}: loss" in out
        assert "trained on 7 windows" in out
    else:
        assert out == ""


# predict() on a series other than the fitted one: it returned the change
# points of fit whatever X.

REFIT_WARNING = "differs from that given to fit"


def test_predict_on_another_series_of_the_same_length(solver_calls):
    x1, x2 = _correlated(0.9, -0.9), _correlated(-0.9, 0.9)
    expected = TGLADDetector(**WINDOWS).fit_predict(x2)
    detector = TGLADDetector(**WINDOWS).fit(x1)
    fitted, scores = detector.change_points_, detector.change_scores_
    assert not np.array_equal(expected, fitted)
    with pytest.warns(UserWarning, match=REFIT_WARNING):
        np.testing.assert_array_equal(detector.predict(x2), expected)
    # the fitted attributes still describe x1
    np.testing.assert_array_equal(detector.change_points_, fitted)
    np.testing.assert_array_equal(detector.change_scores_, scores)


def test_predict_on_a_shorter_series(solver_calls):
    # predict() used to return [100, 150, 200] on a series of 200 points
    x1 = _correlated(0.9, -0.9)
    expected = TGLADDetector(**WINDOWS).fit_predict(x1[:200])
    detector = TGLADDetector(**WINDOWS).fit(x1)
    with pytest.warns(UserWarning, match=REFIT_WARNING):
        cps = detector.predict(x1[:200])
    np.testing.assert_array_equal(cps, expected)
    assert np.all(cps < 200)


def test_predict_after_the_fit_series_is_modified_in_place(solver_calls):
    x = _correlated(0.9, -0.9)
    expected = TGLADDetector(**WINDOWS).fit_predict(_correlated(-0.9, 0.9))
    detector = TGLADDetector(**WINDOWS).fit(x)
    x[:] = _correlated(-0.9, 0.9)
    with pytest.warns(UserWarning, match=REFIT_WARNING):
        np.testing.assert_array_equal(detector.predict(x), expected)


def test_predict_on_the_fit_series_reuses_the_fit(solver_calls):
    x = _correlated(0.9, -0.9)
    detector = TGLADDetector(**WINDOWS).fit(x)
    n_batches = len(solver_calls)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # equal values in a new array are the series given to fit
        cps = detector.predict(x.copy())
    np.testing.assert_array_equal(cps, detector.change_points_)
    # no new training
    assert len(solver_calls) == n_batches
