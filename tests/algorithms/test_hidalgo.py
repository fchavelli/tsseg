# SPDX-License-Identifier: AGPL-3.0-only
"""Tests specific to HidalgoDetector."""

import inspect
import warnings

import numpy as np
import pytest

from tsseg.algorithms import HidalgoDetector


def test_prior_lists_match_the_same_numpy_arrays():
    X = np.random.default_rng(0).normal(size=(10, 2))
    settings = dict(
        K_states=2,
        fixed_Z=True,
        use_Potts=False,
        n_iter=30,
        burn_in=0.0,
        sampling_rate=1,
        seed=13,
    )
    priors = {"a": [1.0, 1.0], "b": [1.0, 1.0], "c": [1.0, 1.0], "f": [1.0, 1.0]}
    expected = HidalgoDetector(
        **settings, **{name: np.array(value) for name, value in priors.items()}
    ).fit(X)
    actual = HidalgoDetector(**settings, **priors).fit(X)
    for name in ("_d", "_p", "_Pi", "_Z"):
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name))
    assert priors == {
        "a": [1.0, 1.0],
        "b": [1.0, 1.0],
        "c": [1.0, 1.0],
        "f": [1.0, 1.0],
    }


@pytest.mark.parametrize("name", ["a", "b", "c", "f"])
@pytest.mark.parametrize(
    "value",
    [
        [0.0, 1.0],
        [-1.0, 1.0],
        [np.nan, 1.0],
        [np.inf, 1.0],
        [1.0],
        [1.0, 1.0, 1.0],
        [[1.0, 1.0]],
    ],
)
def test_prior_vectors_require_finite_positive_entries_and_correct_shape(name, value):
    X = np.random.default_rng(0).normal(size=(10, 2))
    with pytest.raises(ValueError, match=name):
        HidalgoDetector(K_states=2, **{name: value}).fit(X)


def test_unrepresentable_dimension_draw_fails_explicitly():
    X = np.random.default_rng(0).normal(size=(10, 2))
    with pytest.raises(FloatingPointError, match="dimension draw"):
        HidalgoDetector(
            K_states=2,
            a=[1.0, 1e-300],
            fixed_Z=True,
            use_Potts=False,
            n_iter=30,
            burn_in=0.0,
            sampling_rate=1,
        ).fit(X)


@pytest.mark.parametrize("rate", [1.0, 0.005])
def test_subunit_dimension_prior_samples_the_truncated_gamma(rate):
    """An empty fixed manifold samples its prior, even when shape < 1."""
    from scipy.special import gammainc

    shape = 0.5
    # With fixed Z every point stays in manifold 0, so manifold 1 has the
    # known Gamma(shape, rate) prior, truncated to the proposal's [0, 200).
    X = np.random.default_rng(0).normal(size=(10, 2))
    model = HidalgoDetector(
        K_states=2,
        a=np.array([shape, shape]),
        b=np.array([1.0, rate]),
        fixed_Z=True,
        use_Potts=False,
        n_iter=1000,
        burn_in=0.0,
        sampling_rate=1,
        seed=13,
    ).fit(X)
    normalizer = gammainc(shape, 200 * rate)
    mean = shape / rate * gammainc(shape + 1, 200 * rate) / normalizer
    second = (
        shape * (shape + 1) / rate**2 * gammainc(shape + 2, 200 * rate) / normalizer
    )
    standard_error = np.sqrt((second - mean**2) / 1000)
    assert abs(model._d[1] - mean) < 6 * standard_error


# the parameters and the series of the docstring example
PARAMS = {"K_states": 2, "burn_in": 0.8, "n_iter": 100, "seed": 10}
FIT_LABELS = [1, 1, 1, 1, 1, 1, 0, 0, 0, 0]


def _two_groups():
    rng = np.random.RandomState(123)
    x = rng.rand(10, 3)
    x[:6, 1:] += 10
    x[6:, 1:] = 0
    return x


def test_predict_on_another_series_of_the_same_length():
    # predict() used to return the labels of the series given to fit
    x1 = _two_groups()
    x2 = x1[::-1].copy()
    expected = HidalgoDetector(**PARAMS).fit_predict(x2)
    assert expected.tolist() == [0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
    detector = HidalgoDetector(**PARAMS).fit(x1)
    posterior = detector._Pi.copy()
    with pytest.warns(UserWarning, match="differs from that given to fit"):
        assert detector.predict(x2).tolist() == expected.tolist()
    # the fitted attributes still describe x1
    np.testing.assert_array_equal(detector._Pi, posterior)
    assert detector.predict(x1).tolist() == FIT_LABELS


def test_predict_on_a_longer_series_returns_one_label_per_time_point():
    # predict() used to return the 10 labels of the series given to fit
    x1 = _two_groups()
    x_long = np.vstack([x1, x1[:4]])
    expected = HidalgoDetector(**PARAMS).fit_predict(x_long)
    assert len(expected) == 14
    detector = HidalgoDetector(**PARAMS).fit(x1)
    with pytest.warns(UserWarning, match="differs from that given to fit"):
        assert detector.predict(x_long).tolist() == expected.tolist()


def test_predict_after_the_fit_series_is_modified_in_place():
    x1 = _two_groups()
    x = x1.copy()
    detector = HidalgoDetector(**PARAMS).fit(x)
    x[:] = x1[::-1]
    with pytest.warns(UserWarning, match="differs from that given to fit"):
        assert detector.predict(x).tolist() == [0, 0, 0, 0, 1, 1, 1, 1, 1, 1]


def test_predict_on_the_fit_series_reuses_the_fit(monkeypatch):
    x1 = _two_groups()
    detector = HidalgoDetector(**PARAMS).fit(x1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # equal values in a new array are the series given to fit
        assert detector.predict(x1.copy()).tolist() == FIT_LABELS
        assert detector.fit_predict(x1).tolist() == FIT_LABELS
    fitted_labels = detector._Z
    posterior = detector._Pi

    def unexpected_fit(*args, **kwargs):
        pytest.fail("A cached prediction must not refit the detector")

    monkeypatch.setattr(HidalgoDetector, "_fit", unexpected_fit)
    assert detector.predict(x1.copy()).tolist() == FIT_LABELS
    assert detector._Z is fitted_labels
    assert detector._Pi is posterior


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("fit_predict", [False, True])
def test_editing_prediction_labels_preserves_the_fitted_states(axis, fit_predict):
    x = _two_groups()
    data = x if axis == 0 else x.T
    detector = HidalgoDetector(**PARAMS, axis=axis)
    if fit_predict:
        labels = detector.fit_predict(data)
    else:
        labels = detector.fit(data).predict(data)
    assert labels.tolist() == FIT_LABELS
    posterior = detector._Pi.copy()

    # A caller may relabel a prediction without changing the fitted manifolds.
    labels[:] = -1

    assert detector.predict(data.copy()).tolist() == FIT_LABELS
    np.testing.assert_array_equal(detector._Pi, posterior)
    np.testing.assert_array_equal(detector._Z, FIT_LABELS)


@pytest.mark.slow
def test_points_without_a_probable_state_are_labelled_minus_one():
    # a line and a three-dimensional cloud: intrinsic dimensions 1 and 3
    rng = np.random.default_rng(0)
    line = np.c_[rng.normal(size=30), np.zeros(30), np.zeros(30)]
    cloud = rng.normal(size=(30, 3)) + 5
    x = np.r_[line, cloud]
    detector = HidalgoDetector(K_states=2, n_iter=200, seed=0).fit(x)
    labels = detector.predict(x)
    best = detector._Pi.max(axis=0)
    assert np.any(best < 0.8)
    np.testing.assert_array_equal(labels == -1, best < 0.8)
    np.testing.assert_array_equal(
        labels[best >= 0.8], detector._Pi.argmax(axis=0)[best >= 0.8]
    )
    assert set(labels.tolist()) == {-1, 0, 1}


def test_constructor_arguments_are_keyword_only_with_axis_last():
    params = list(inspect.signature(HidalgoDetector.__init__).parameters.values())[1:]
    assert all(p.kind is inspect.Parameter.KEYWORD_ONLY for p in params)
    assert params[-1].name == "axis"
    assert params[-1].default == 0
    with pytest.raises(TypeError):
        HidalgoDetector("euclidean")


@pytest.mark.parametrize("fit_axis", [None, 0, 1])
def test_axis_one_reads_time_along_the_columns(fit_axis):
    x = _two_groups()
    # the detector's axis tells how fit() reads X when no axis is given
    data = x if fit_axis == 0 else x.T
    detector = HidalgoDetector(**PARAMS, axis=1)
    labels = detector.fit_predict(data, axis=fit_axis)
    assert labels.tolist() == FIT_LABELS
    assert detector.axis == 1
    with pytest.warns(UserWarning, match="differs from that given to fit"):
        reverse = x[::-1] if fit_axis == 0 else x[::-1].T
        assert detector.predict(reverse, axis=fit_axis).tolist() == [
            0,
            0,
            0,
            0,
            1,
            1,
            1,
            1,
            1,
            1,
        ]
