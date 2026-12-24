# SPDX-License-Identifier: AGPL-3.0-only
"""Behavioural tests of BeastDetector (need Rbeast >= 0.1.25)."""

import warnings
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("Rbeast")

from tsseg.algorithms import BeastDetector  # noqa: E402
from tsseg.algorithms.beast import detector as beast_module  # noqa: E402


def _step(n=1000, at=500, rng=0):
    rng = np.random.default_rng(rng)
    x = rng.normal(0, 0.3, n)
    x[at:] += 3.0
    return x


def test_change_point_is_first_index_of_new_segment():
    """Rbeast counts time from 1: the CP used to come out one sample late."""
    assert BeastDetector().fit_predict(_step()).tolist() == [500]


def test_change_point_with_deltat():
    assert BeastDetector(deltat=0.5).fit_predict(_step()).tolist() == [500]


def test_multivariate_native():
    x = _step()
    X = np.c_[x, x + np.random.default_rng(1).normal(0, 0.3, len(x))]
    assert BeastDetector().fit_predict(X).tolist() == [500]


@pytest.mark.parametrize("strategy", ["native", "l2", "ensembling"])
def test_tcp_minmax_applies_to_every_multivariate_strategy(strategy):
    """``"native"`` (``beast123``) used to ignore the trend prior."""
    x = _step()
    X = np.c_[x, x + np.random.default_rng(1).normal(0, 0.3, len(x))]
    detector = BeastDetector(tcp_minmax=(0, 0), multivariate_strategy=strategy)
    assert detector.fit_predict(X).tolist() == []


@pytest.mark.parametrize("strategy", ["native", "l2"])
def test_max_cps_above_the_maximum_of_tcp_minmax(strategy):
    """The raised prior can exceed ten changes without requiring perfect recall.

    Rbeast's CPU-specific numerical routines can follow different MCMC paths
    at the same seed. Detecting 13 of these 14 changes still demonstrates
    that the old ``tcp_minmax[1] = 10`` cap has been lifted.
    """
    rng = np.random.default_rng(0)
    truth = np.arange(100, 1500, 100)
    x = np.repeat(np.arange(15.0) % 2 * 3, 100) + rng.normal(0, 0.3, 1500)
    X = x if strategy == "l2" else np.c_[x, x + rng.normal(0, 0.3, 1500)]
    cps = BeastDetector(max_cps=14, multivariate_strategy=strategy).fit_predict(X)
    assert 10 < len(cps) <= 14, cps
    matched_truth = truth[np.abs(cps[:, None] - truth).argmin(axis=1)]
    assert len(np.unique(matched_truth)) == len(cps), cps
    assert np.abs(cps - matched_truth).max() <= 2, cps


@pytest.mark.parametrize("n_channels", [1, 2])
def test_sse_rerun_finds_the_change_point(monkeypatch, n_channels):
    """Rbeast accepts the SSE rerun of a failed run (the failure is forced here)."""
    # The first run (of each channel, with "native") counts as failed, the
    # rerun does not.
    failed = iter([True] * n_channels)
    monkeypatch.setattr(beast_module, "_all_nan_output", lambda o: next(failed, False))
    x = _step()
    if n_channels == 2:
        x = np.c_[x, x + np.random.default_rng(1).normal(0, 0.3, len(x))]
    with pytest.warns(RuntimeWarning, match="cputype='sse'"):
        cps = BeastDetector().fit_predict(x)
    assert cps.tolist() == [500]


def _cpu_has_avx512():
    """Whether ``/proc/cpuinfo`` lists AVX-512 (``False`` where it is absent)."""
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            return "avx512f" in f.read()
    except OSError:
        return False


def test_long_univariate_series_returns():
    """Rbeast 0.1.15 never returned beyond about 4,600 points.

    Rbeast picks its numerical routines by CPU instruction set, so a fixed
    seed gives the same output on one machine only (zhaokg/Rbeast#53). The
    detector no longer lets it take the AVX-512 ones. On some CI machines with AVX-512 CPUs, Rbeast 0.1.25
    returned NaN for every output on this series (zhaokg/Rbeast#56); the
    detector then reruns Rbeast with its SSE routines. This test long marked
    the case as an expected failure when the rerun returned NaN too, but the
    rerun found the change point in all 10 CI jobs (out of 177, 27 October to
    6 November 2026) in which the first run returned NaN, so the change point
    is now required on every CPU. When the rerun was needed, the test says so
    in a warning.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cps = BeastDetector().fit_predict(_step(n=6000, at=3000))
    messages = [str(w.message) for w in caught]
    sse_rerun = any("cputype='sse'" in m for m in messages)
    nan_output = cps.size == 0 and any(
        "returned nan for ncp_median" in m for m in messages
    )
    avx512 = _cpu_has_avx512()
    assert 3000 in cps, f"{cps=}, {nan_output=}, {sse_rerun=}, {avx512=}"
    if sse_rerun:
        # Visible in the warnings summary: the record that the rerun works.
        warnings.warn(
            f"Rbeast returned NaN for every output on this CPU ({avx512=}); "
            "the rerun with cputype='sse' found the change point at 3000",
            UserWarning,
            stacklevel=1,
        )


def test_default_seed_is_reproducible():
    x = np.random.default_rng(2).normal(size=800)
    x[400:] += 1.0
    a = BeastDetector().fit_predict(x)
    b = BeastDetector().fit_predict(x)
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("strategy", ["l2", "native"])
def test_the_seed_fixes_every_probability(monkeypatch, strategy):
    """Not only the change points, which often agree between two seeds.

    With the AVX-512 routines of Rbeast 0.1.25, the state of the random
    generator depended on what the stack held before the call: the
    probabilities changed from one call to the next, the change points now
    and then.
    """
    rb = beast_module._import_rbeast()
    name = "beast" if strategy == "l2" else "beast123"
    run, probabilities = getattr(rb, name), []

    def record(*args, **kwargs):
        output = run(*args, **kwargs)
        probabilities.append(np.array(output.trend.cpOccPr, dtype=float))
        return output

    monkeypatch.setattr(rb, name, record)
    x = np.random.default_rng(2).normal(size=(800, 1))
    x[400:] += 1.0
    x = np.repeat(x, 1 if strategy == "l2" else 2, axis=1)
    for seed in (1, 1, 1, 2):
        BeastDetector(multivariate_strategy=strategy, mcmc_seed=seed).fit_predict(x)
        # Other work between two calls, to change what the stack holds.
        np.linalg.svd(np.random.default_rng(len(probabilities)).normal(size=(60, 60)))
    per_call = len(probabilities) // 4
    first, *same, other = [
        np.concatenate(probabilities[i * per_call : (i + 1) * per_call], axis=None)
        for i in range(4)
    ]
    for again in same:
        np.testing.assert_array_equal(again, first)
    assert not np.array_equal(other, first), "the seed has no effect"


def test_avx512_is_detected():
    """NumPy, through a private name, agrees with the kernel."""
    if not Path("/proc/cpuinfo").exists():
        pytest.skip("no /proc/cpuinfo")
    assert beast_module._cpu_has_avx512() == _cpu_has_avx512()


@pytest.mark.parametrize(
    ("n_timepoints", "n_channels", "strategy"),
    [
        (2, 1, "native"),
        (2, 2, "l2"),
        (2, 2, "ensembling"),
        (2, 2, "native"),
        (1, 1, "native"),
    ],
)
def test_series_too_short_for_rbeast_returns_no_change_point(
    n_timepoints, n_channels, strategy, capfd
):
    """Rbeast refuses fewer than three values and raised ``SystemError``."""
    X = np.arange(float(n_timepoints * n_channels)).reshape(n_timepoints, -1)
    if n_channels == 1:
        X = X.ravel()
    cps = BeastDetector(multivariate_strategy=strategy).fit_predict(X)
    assert cps.dtype == np.int64
    assert cps.tolist() == []
    assert "ERROR" not in capfd.readouterr().out
