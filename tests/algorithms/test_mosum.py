# SPDX-License-Identifier: AGPL-3.0-only
"""Tests of MOSUMDetector (port of the R package mosum 1.3.0)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.special import ndtri

from tsseg.algorithms import MOSUMDetector
from tsseg.algorithms.mosum import core

# ---------------------------------------------------------------------------
# R's random number generator (Mersenne-Twister, Inversion), to regenerate
# the testData series of the package's JSS paper exactly.
# ---------------------------------------------------------------------------


def r_rnorm(n: int, seed: int) -> np.ndarray:
    """``set.seed(seed); rnorm(n)`` with R's default generators."""
    mask = 0xFFFFFFFF
    s = seed & mask
    for _ in range(50):  # initial scrambling of RNG_Init
        s = (69069 * s + 1) & mask
    key = []
    for _ in range(625):  # dummy[0] (mti, reset to 624) and mt[0..623]
        s = (69069 * s + 1) & mask
        key.append(s)
    bitgen = np.random.MT19937(0)
    bitgen.state = {
        "bit_generator": "MT19937",
        "state": {"key": np.array(key[1:], dtype=np.uint32), "pos": 624},
    }
    u = bitgen.random_raw(2 * n).astype(float) * 2.3283064365386963e-10
    u = np.where(u <= 0, 0.5 * 2.328306437080797e-10, u)  # fixup()
    big = 134217728  # 2^27, norm_rand() with INVERSION
    return ndtri((np.floor(big * u[0::2]) + u[1::2]) / big)


def r_test_data(lengths, means, sds, seed: int) -> np.ndarray:
    """``testData(lengths=, means=, sds=, seed=)$x`` of the R package."""
    mu = np.repeat(np.asarray(means, dtype=float), lengths)
    sd = np.repeat(np.asarray(sds, dtype=float), lengths)
    return mu + r_rnorm(mu.size, seed) * sd


def r_blocks(seed: int) -> np.ndarray:
    """``testData(model = "blocks", seed = seed)$x``."""
    means = [0, 14.64, -3.66, 7.32, -7.32, 10.98, -4.39, 3.29, 19.03, 7.68, 15.37, 0]
    ends = np.array([205, 267, 308, 472, 512, 820, 902, 1332, 1557, 1598, 1659]) - 1
    lengths = np.diff(np.concatenate(([0], ends, [2048])))
    return r_test_data(lengths, means, [10] * 12, seed)


def test_r_rnorm_matches_r():
    # set.seed(1); rnorm(3) in R 3.6+ prints -0.6264538 0.1836433 -0.8356286
    assert np.allclose(r_rnorm(3, 1), [-0.6264538, 0.1836433, -0.8356286], atol=1e-7)


# ---------------------------------------------------------------------------
# Examples of the JSS paper (Meier, Kirch and Cho, 2021), exact outputs
# ---------------------------------------------------------------------------


def test_jss_bottom_up_example():
    # Section 3.3: multiscale.bottomUp(x, G = c(30, 50, 80, 130))
    x = r_test_data([50, 50, 200, 300], [0, 1, 3, 0], [1] * 4, seed=123)
    det = MOSUMDetector(procedure="bottom_up", bandwidths=[30, 50, 80, 130])
    np.testing.assert_array_equal(det.fit_predict(x), [50, 100, 300])
    np.testing.assert_array_equal(det.candidates_, [50, 96, 100, 300])


def test_jss_local_prune_user_grid_example():
    # Section 3.4: multiscale.localPrune(x, G = c(30, 50, 80, 130))
    x = r_test_data([50, 50, 200, 300], [0, 1, 3, 0], [1] * 4, seed=123)
    det = MOSUMDetector(bandwidths=[30, 50, 80, 130])
    np.testing.assert_array_equal(det.fit_predict(x), [50, 100, 300])
    np.testing.assert_array_equal(det.candidates_, [48, 50, 86, 96, 100, 300])


def test_jss_single_asymmetric_example():
    # Section 4.1: mosum(x1, G = 40, G.right = 60, var.est.method = "mosum.min")
    x = r_test_data([200, 400, 200], [0, 2, 1], np.sqrt([1, 0.8, 0.5]), seed=111)
    det = MOSUMDetector(
        procedure="single", bandwidths=(40, 60), var_est_method="mosum_min"
    )
    np.testing.assert_array_equal(det.fit_predict(x), [205, 600])


def test_jss_local_prune_blocks_example():
    # Section 4.3: multiscale.localPrune(x3, alpha = 0.4, pen.exp = 1.01)
    x = r_blocks(seed=123)
    det = MOSUMDetector(alpha=0.4)
    expected = [200, 266, 307, 471, 511, 818, 902, 1331, 1555, 1597, 1654]
    np.testing.assert_array_equal(det.fit_predict(x), expected)
    pooled = [29, 98, 148, 186, 195, 200, 203, 204, 205, 206, 208, 266, 307]
    pooled += [308, 315, 316, 387, 432, 438, 471, 472, 489, 510, 511, 512, 520]
    pooled += [521, 524, 783, 809, 810, 818, 819, 901, 902, 952, 1238, 1279, 1280]
    pooled += [1322, 1331, 1340, 1347, 1353, 1460, 1469, 1546, 1547, 1548, 1555]
    pooled += [1556, 1557, 1595, 1596, 1597, 1605, 1606, 1646, 1654, 1655, 1658]
    pooled += [1659, 1673, 1683]
    np.testing.assert_array_equal(det.candidates_, pooled)
    assert det.bandwidths_[0] == (10, 10)


# ---------------------------------------------------------------------------
# Statistic, thresholds and bandwidths against direct formulas
# ---------------------------------------------------------------------------


def _direct_stat(x, k, gl, gr, method):
    """JSS eqs. (2), (10)-(13) at package position k (split after x[k-1])."""
    left, right = x[k - gl : k], x[k : k + gr]
    diff = right.mean() - left.mean()
    scale = math.sqrt(gl * gr / (gl + gr))
    var_l, var_r = left.var(), right.var()
    var = {
        "mosum": (var_l + var_r) / 2,
        "mosum_min": min(var_l, var_r),
        "mosum_max": max(var_l, var_r),
    }[method]
    return scale * abs(diff) / math.sqrt(var)


@pytest.mark.parametrize("method", ["mosum", "mosum_min", "mosum_max"])
@pytest.mark.parametrize("gl,gr", [(15, 15), (10, 25), (30, 12)])
def test_statistic_matches_direct_formula(method, gl, gr):
    rng = np.random.default_rng(1)
    x = rng.normal(5.0, 2.0, 200)
    stat = core.mosum_statistic(x, gl, gr, method, boundary_extension=False)
    for k in range(gl, 200 - gr + 1):
        assert stat[k - 1] == pytest.approx(_direct_stat(x, k, gl, gr, method))
    assert np.isnan(stat[: gl - 1]).all() and np.isnan(stat[200 - gr :]).all()


def test_boundary_extension_is_a_cusum():
    rng = np.random.default_rng(2)
    x = rng.normal(size=120)
    gl, gr = 20, 30
    stat = core.mosum_statistic(x, gl, gr, "mosum", boundary_extension=True)
    var_gl = core.mosum_statistic(x, gl, gr, "mosum", False)[gl - 1]
    sigma_l = abs(
        (x[gl : gl + gr].mean() - x[:gl].mean()) * math.sqrt(gl * gr / (gl + gr))
    )
    sigma_l /= var_gl  # local standard deviation at G_left
    head = x[: gl + gr]
    for k in (1, 7, gl):
        n0 = gl + gr
        cusum = math.sqrt(n0 / (k * (n0 - k))) * abs(k * head.mean() - head[:k].sum())
        assert stat[k - 1] == pytest.approx(cusum / sigma_l)
    assert stat[-1] == 0.0
    assert np.isfinite(stat).all()


def test_critical_value_and_p_value_are_consistent():
    for n, gl, gr, alpha in [
        (100, 20, 20, 0.05),
        (2048, 10, 30, 0.1),
        (800, 40, 60, 0.4),
    ]:
        thr = core.critical_value(n, gl, gr, alpha)
        assert core.p_value(thr, n, gl, gr) == pytest.approx(alpha)
    assert core.critical_value(500, 20, 20, 0.01) > core.critical_value(
        500, 20, 20, 0.1
    )


def test_default_bandwidths():
    assert core.default_bandwidths(2048) == [10, 20, 30, 50, 80, 130]
    assert core.default_bandwidths(600, g_min=30) == [30, 60]
    grid = core.multiscale_grid([10, 20, 50], max_unbalance=4)
    assert grid == [
        (10, 10),
        (10, 20),
        (20, 10),
        (20, 20),
        (20, 50),
        (50, 20),
        (50, 50),
    ]


def test_eta_criterion_monotone_in_eta():
    # Package test: the set of change points grows as eta decreases.
    x = r_test_data([100, 50, 200, 100], [0, 2, -1, 1], [1] * 4, seed=7)
    for boundary in (True, False):
        previous: set[int] = set()
        for eta in np.arange(10, 0, -1) / 10:
            cpts = core.mosum_single(
                x, 12, 12, alpha=0.3, eta=eta, boundary_extension=boundary
            ).cpts
            assert previous <= set(cpts.tolist())
            previous = set(cpts.tolist())


def test_epsilon_criterion_monotone_in_epsilon():
    x = r_test_data([100, 50, 200, 100], [0, 2, -1, 1], [1] * 4, seed=8)
    for boundary in (True, False):
        previous: set[int] = set()
        for eps in np.arange(10, 0, -1) / 10:
            cpts = core.mosum_single(
                x, 12, 12, alpha=0.3, criterion="epsilon", epsilon=eps,
                boundary_extension=boundary,
            ).cpts  # fmt: skip
            assert previous <= set(cpts.tolist())
            previous = set(cpts.tolist())


# ---------------------------------------------------------------------------
# Exhaustive search: vectorised port against a literal port of exhaust_bic.h
# ---------------------------------------------------------------------------


def _local_cost(icomb, sub_sums):
    m = sub_sums.shape[0] - 1
    res = a = b = c = 0.0
    for j in range(m + 1):
        a += sub_sums[j, 3]
        b += sub_sums[j, 2]
        c += sub_sums[j, 1] - sub_sums[j, 0] + 1
        if j == m or icomb & (1 << j):
            res += a - b * b / c
            a = b = c = 0.0
    return res


def _next_perm(v):
    t = (v | (v - 1)) + 1
    return t | ((((t & -t) // (v & -v)) >> 1) - 1)


def _literal_exhaust(cand, sub_sums, strength, log_pen, n, auc, min_cost):
    m = len(cand)
    size = 1 << m
    pen = math.log(n) ** strength if log_pen else n**strength
    inf = math.inf
    flag, sc, cost, num = [True] * size, [inf] * size, [inf] * size, [None] * size
    mcl = _local_cost(size - 1, sub_sums)
    cost[size - 1] = mcl
    sc[size - 1] = n / 2 * math.log(min_cost / n) + auc * pen
    num[size - 1] = m
    final, m_star, level = [], m, m

    def child_sc(i, k):
        cost[i] = _local_cost(i, sub_sums)
        num[i] = k
        sc[i] = n / 2 * math.log((min_cost - mcl + cost[i]) / n) + (auc - m + k) * pen

    while level > 0:
        p, count = (1 << level) - 1, 0
        while p < size:
            if not flag[p]:
                for b in range(m):
                    ch = p ^ (1 << b)
                    if flag[ch] and ch < p:
                        flag[ch] = False
            else:
                count += 1
                final.append(p)
                m_star = min(m_star, level)
            p = _next_perm(p)
        if count == 0:
            break
        p = (1 << level) - 1
        while p < size:
            if flag[p]:
                for b in range(m):
                    ch = p ^ (1 << b)
                    if ch < p and flag[ch]:
                        if cost[ch] == inf:
                            child_sc(ch, level - 1)
                        if sc[p] < sc[ch]:
                            flag[ch] = False
            p = _next_perm(p)
        level -= 1
    if cost[0] != inf and flag[0]:
        final.append(0)
        m_star = 0
    best, min_sc = 0, inf
    for j in final:
        if m_star <= num[j] <= m_star + 2:
            if sc[j] < min_sc:
                min_sc, best = sc[j], j
            if num[j] >= 1:
                left = 1 << (j.bit_length() - 1)
                right = (j & -j) if num[j] >= 2 else left
                todo = [(j - left, num[j] - 1)]
                if num[j] >= 2:
                    todo += [(j - right, num[j] - 1), (j - left - right, num[j] - 2)]
                for jj, k in todo:
                    if cost[jj] == inf:
                        child_sc(jj, k)
                    if sc[jj] < min_sc:
                        min_sc, best = sc[jj], jj
    return [cand[b] for b in range(m) if best & (1 << b)]


@pytest.mark.parametrize("seed", range(12))
def test_vectorised_exhaustive_search_matches_literal_port(seed):
    rng = np.random.default_rng(seed)
    m = int(rng.integers(1, 9))
    n = 400
    cand = np.sort(rng.choice(np.arange(20, n - 20), size=m, replace=False))
    bounds = [0, *cand.tolist(), n]
    means = rng.normal(0, rng.uniform(0.2, 2.0), m + 1)
    x = np.repeat(means, np.diff(bounds)) + rng.normal(size=n)
    sub = core._extract_sub(bounds, x)
    min_cost = float(np.sum(sub[:, 3] - sub[:, 2] ** 2 / (sub[:, 1] - sub[:, 0] + 1)))
    auc = m + int(rng.integers(0, 4))
    for log_pen, strength in ((True, 1.01), (True, 1.5), (False, 0.3)):
        args = (list(cand), sub, strength, log_pen, n, auc, min_cost)
        chosen, _ = core._exhaust_sc(*args)
        assert chosen == _literal_exhaust(*args)


# ---------------------------------------------------------------------------
# Detector behaviour
# ---------------------------------------------------------------------------


def _steps(seed=0):
    rng = np.random.default_rng(seed)
    return np.concatenate(
        [rng.normal(0, 1, 300), rng.normal(3, 1, 200), rng.normal(0.5, 1, 300)]
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"rule": "jump"},
        {"criterion": "epsilon"},
        {"penalty": "polynomial", "pen_exp": 0.3},
        {"procedure": "bottom_up"},
        {"procedure": "single", "bandwidths": 60},
        {"procedure": "single", "bandwidths": 60, "boundary_extension": False},
    ],
)
def test_detects_mean_changes(kwargs):
    cps = MOSUMDetector(**kwargs).fit_predict(_steps())
    assert len(cps) == 2
    assert abs(cps[0] - 300) <= 5 and abs(cps[1] - 500) <= 5


def test_pure_noise_and_constant_series():
    rng = np.random.default_rng(3)
    assert MOSUMDetector().fit_predict(rng.normal(size=1000)).size == 0
    assert MOSUMDetector().fit_predict(np.full(500, 3.0)).size == 0
    assert MOSUMDetector(procedure="bottom_up").fit_predict(np.ones(400)).size == 0


def test_flat_stretches_have_zero_variance():
    # Steps between exactly flat stretches: the steps are found, not the
    # rounding noise of the moving sums (the package gives [19, 200]).
    x = np.repeat([0.0, 5.0, 0.0], [100, 100, 100])
    for kwargs in ({}, {"procedure": "bottom_up"}, {"bandwidths": 20}):
        np.testing.assert_array_equal(
            MOSUMDetector(**kwargs).fit_predict(x), [100, 200]
        )
        np.testing.assert_array_equal(
            MOSUMDetector(**kwargs).fit_predict(x + 1e6), [100, 200]
        )


def test_bottom_up_sorts_given_bandwidths():
    rng = np.random.default_rng(0)
    x = _steps() + rng.normal(0, 0.5, 800)
    a = MOSUMDetector(procedure="bottom_up", bandwidths=[130, 80, 50, 40])
    b = MOSUMDetector(procedure="bottom_up", bandwidths=[40, 50, 80, 130])
    np.testing.assert_array_equal(a.fit_predict(x), b.fit_predict(x))


def test_short_series_and_invalid_bandwidths():
    x = np.random.default_rng(4).normal(size=18)
    assert MOSUMDetector().fit_predict(x).size == 0  # default grid all >= n / 2
    with pytest.raises(ValueError, match="smaller than n / 2"):
        MOSUMDetector(bandwidths=[5, 10]).fit_predict(x)
    with pytest.raises(ValueError, match="requires bandwidths"):
        MOSUMDetector(procedure="single").fit_predict(_steps())
    with pytest.raises(ValueError, match="one bandwidth or a pair"):
        MOSUMDetector(procedure="single", bandwidths=[10, 20, 30]).fit_predict(_steps())
    with pytest.raises(ValueError, match="criterion"):
        MOSUMDetector(procedure="bottom_up", criterion="epsilon").fit_predict(_steps())


def test_small_bottom_up_bandwidth_warns():
    with pytest.warns(UserWarning, match="Smallest bandwidth"):
        MOSUMDetector(procedure="bottom_up", bandwidths=[10, 40]).fit_predict(_steps())


def test_multivariate_input_is_rejected():
    with pytest.raises(ValueError):
        MOSUMDetector().fit_predict(np.random.default_rng(5).normal(size=(300, 2)))


def test_manual_thinning_of_many_conflicting_candidates(monkeypatch):
    # The package thins more than 24 conflicting candidates; a lower limit
    # runs the same branch on a small case (24 candidates take ~40 s).
    monkeypatch.setattr(core, "_THRESH_MANUAL_MERGING", 4)
    rng = np.random.default_rng(6)
    x = np.concatenate([rng.normal(0, 1, 200), rng.normal(4, 1, 200)])
    pos = np.array([190, 194, 197, 200, 203, 205, 208, 212])
    rows = np.array(
        [[p, 60, 60, 120, 1e-3 * (1 + abs(p - 200)), 1.0] for p in pos], dtype=float
    )
    with pytest.warns(UserWarning, match="thinning manually"):
        est = core._local_prune(x - x.mean(), rows, "pval", True, 1.01)
    assert est == [200]
