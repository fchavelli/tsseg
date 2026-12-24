# SPDX-License-Identifier: AGPL-3.0-only AND GPL-3.0-or-later
"""MOSUM procedures for multiple changes in the mean (port of R ``mosum`` 1.3.0).

Adapted from the R package mosum 1.3.0 (CRAN, 2026-12-09; GPL (>= 3)),
Copyright (C) Alexander Meier, Haeran Cho, Claudia Kirch and Niclas
Stoffregen: ``R/mosum_stat.R`` (``mosum.stat``), ``R/mosum.R`` (``mosum``),
``R/mosum_test.R`` (critical value and p-value), ``R/bandwidth.R``
(``bandwidths.default``, ``multiscale.grid``), ``R/bottom_up.R``
(``multiscale.bottomUp``), ``R/local_prune.R`` (``multiscale.localPrune``,
``local.prune``, ``local.env``, ``dup.merge``), ``src/mosum_util.cpp``
(``rolling_sum``, ``eta_criterion_help``) and ``src/exhaust_bic.cpp`` /
``src/exhaust_bic.h`` (``extract_sub``, ``exhaust_sc``). See ``LICENSE`` in
this directory.

Indexing: a change point ``k`` of the package (the last point of a segment,
counted from one) is the first point of the next segment counted from zero,
which is the tsseg convention, so the values are returned unchanged.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

__all__ = [
    "MosumResult",
    "critical_value",
    "default_bandwidths",
    "mosum_single",
    "mosum_statistic",
    "multiscale_bottom_up",
    "multiscale_grid",
    "multiscale_local_prune",
    "p_value",
]

# Above this number of conflicting candidates, the package thins them
# manually before its exhaustive search (``THRESH_MANUAL_MERGING``).
_THRESH_MANUAL_MERGING = 24
# Number of combinations evaluated at once in the vectorised exhaustive search.
_CHUNK = 1 << 15


@dataclass
class MosumResult:
    """Change points and candidates of a MOSUM procedure."""

    cpts: np.ndarray
    candidates: np.ndarray
    bandwidths: list[tuple[int, int]] = field(default_factory=list)
    p_values: np.ndarray | None = None
    stat: np.ndarray | None = None
    threshold: float | None = None


# ---------------------------------------------------------------------------
# Statistic, critical value, p-value (mosum_stat.R, mosum_test.R)
# ---------------------------------------------------------------------------


def _asymptotic_a(x: float) -> float:
    return math.sqrt(2.0 * math.log(x))


def _asymptotic_b(x: float, k: float) -> float:
    return (
        2.0 * math.log(x)
        + 0.5 * math.log(math.log(x))
        + math.log((k**2 + k + 1.0) / (k + 1.0))
        - 0.5 * math.log(math.pi)
    )


def critical_value(n: int, g_left: int, g_right: int, alpha: float) -> float:
    """Asymptotic critical value ``mosum.criticalValue`` (JSS eq. 6)."""
    g_min, g_max = min(g_left, g_right), max(g_left, g_right)
    k = g_min / g_max
    loglog = math.log(math.log(1.0 / math.sqrt(1.0 - alpha)))
    return (_asymptotic_b(n / g_min, k) - loglog) / _asymptotic_a(n / g_min)


def p_value(z, n: int, g_left: int, g_right: int) -> np.ndarray:
    """Asymptotic p-value ``mosum.pValue`` of statistic values ``z``."""
    g_min, g_max = min(g_left, g_right), max(g_left, g_right)
    k = g_min / g_max
    z = np.asarray(z, dtype=float)
    a, b = _asymptotic_a(n / g_min), _asymptotic_b(n / g_min, k)
    with np.errstate(over="ignore"):
        return 1.0 - np.exp(-2.0 * np.exp(b - a * z))


def mosum_statistic(
    x: np.ndarray,
    g_left: int,
    g_right: int,
    var_est_method: str = "mosum",
    boundary_extension: bool = True,
) -> np.ndarray:
    """Scaled absolute MOSUM statistic ``mosum.stat`` (JSS eqs. 2-3, 10-14).

    Returns an array of length ``n`` whose entry ``k - 1`` is the statistic at
    the package's position ``k`` (split after the ``k``-th point); undefined
    entries are NaN, as the package's ``NA``.
    """
    x = np.asarray(x, dtype=float)
    n = x.shape[0]
    # The statistic is invariant to a shift of the series; centring keeps the
    # running sums small (and exactly zero on a constant series).
    x = x - x.mean()
    gl, gr = int(g_left), int(g_right)
    g_min, g_max = min(gl, gr), max(gl, gr)
    kk = g_min / g_max
    cs = np.concatenate(([0.0], np.cumsum(x)))
    cs2 = np.concatenate(([0.0], np.cumsum(x * x)))

    k = np.arange(1, n + 1)  # package positions
    unscaled = np.full(n, np.nan)
    valid = (k >= gl) & (k <= n - gr)
    kv = k[valid]
    right = cs[kv + gr] - cs[kv]
    left = cs[kv] - cs[kv - gl]
    unscaled[valid] = (g_min / gr * right - g_min / gl * left) / math.sqrt(
        (kk + 1.0) * g_min
    )

    var_left = np.full(n, np.nan)
    kl = k[k >= gl]
    s_l = cs[kl] - cs[kl - gl]
    var_left[kl - 1] = ((cs2[kl] - cs2[kl - gl]) - s_l**2 / gl) / gl
    var_right = np.full(n, np.nan)
    kr = k[k <= n - gr]
    s_r = cs[kr + gr] - cs[kr]
    var_right[kr - 1] = ((cs2[kr + gr] - cs2[kr]) - s_r**2 / gr) / gr
    if var_est_method == "mosum":
        var = (var_left + var_right) / 2.0
    elif var_est_method == "mosum_min":
        var = np.minimum(var_left, var_right)  # NaN propagates, as pmin
    elif var_est_method == "mosum_max":
        var = np.maximum(var_left, var_right)
    else:
        raise ValueError(f"Unknown variance estimation method {var_est_method!r}")

    if boundary_extension:
        if n > 2 * gl:
            i = np.arange(1, gl + 1)
            weights = np.sqrt((gl + gr) / i / (gl + gr - i))
            m = x[: gl + gr].mean()
            unscaled[:gl] = np.cumsum(m - x[:gl]) * weights
            var[:gl] = var[gl - 1]
        if n > 2 * gr:
            j = np.arange(1, gr + 1)
            with np.errstate(divide="ignore"):
                weights = np.sqrt((gl + gr) / (gr - j) / (gl + j))
            x_rev = x[n - gl - gr :]
            cum = np.cumsum(x_rev.mean() - x_rev)[gl:]
            with np.errstate(invalid="ignore"):
                unscaled[n - gr :] = cum * weights
            unscaled[n - 1] = 0.0
            var[n - gr :] = var[n - gr - 1]
    # Moving sums from cumulative sums carry a rounding error of the order of
    # eps * sum(|x|) (eps * sum(x^2) for the variances): below it, a mean
    # difference or a variance is zero. A flat stretch then has a zero
    # variance, so a step there gives an infinite statistic and no step a NaN
    # (not an exceedance), instead of rounding noise divided by zero or the
    # square root of a negative variance.
    eps = np.finfo(float).eps
    tol_sum = 16.0 * eps * float(np.abs(x).sum())
    tol_var = 16.0 * eps * float((x * x).sum()) / g_min
    unscaled[np.abs(unscaled) <= tol_sum] = 0.0
    var[var <= tol_var] = 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.abs(unscaled) / np.sqrt(var)


# ---------------------------------------------------------------------------
# Single-bandwidth procedure (mosum.R, mosum_util.cpp)
# ---------------------------------------------------------------------------


def _eta_criterion(candidates, stat, eta, gl, gr) -> list[int]:
    """``eta_criterion_help``: keep local maxima of their eta-environment."""
    n = stat.shape[0]
    left_length = math.floor(eta * gl)
    right_length = math.floor(eta * gr)
    out = []
    for k_star in candidates:  # package positions (from one)
        m_star = stat[k_star - 1]
        lo = max(1, k_star - left_length) - 1
        hi = min(n, k_star + right_length) - 1
        # NaN comparisons are false, as in the C++ helper.
        if not np.any(stat[lo : hi + 1] > m_star):
            out.append(int(k_star))
    return out


def _run_counts(exceed: np.ndarray) -> np.ndarray:
    """``exceedings * unlist(lapply(rle(exceedings)$lengths, seq_len))``.

    ``exceed`` holds 1.0, 0.0 or NaN (the package's ``NA``); every NaN is a
    run of its own, as in ``rle``.
    """
    n = exceed.shape[0]
    pos = np.empty(n)
    run = 0
    prev = None
    for i in range(n):
        v = exceed[i]
        same = prev is not None and not np.isnan(v) and not np.isnan(prev) and v == prev
        run = run + 1 if same else 1
        pos[i] = run
        prev = v
    return exceed * pos


def mosum_single(
    x: np.ndarray,
    g_left: int,
    g_right: int,
    *,
    alpha: float = 0.1,
    criterion: str = "eta",
    eta: float = 0.4,
    epsilon: float = 0.2,
    var_est_method: str = "mosum",
    boundary_extension: bool = True,
) -> MosumResult:
    """Single-bandwidth MOSUM procedure (``mosum``; JSS Section 2.2-2.5)."""
    n = x.shape[0]
    gl, gr = int(g_left), int(g_right)
    g_min, g_max = min(gl, gr), max(gl, gr)
    if g_max / g_min > 4:
        warnings.warn(
            "Bandwidths are too unbalanced: max(G, G_right) / min(G, G_right) "
            "<= 4 is recommended for the asymptotic critical value.",
            UserWarning,
            stacklevel=3,
        )
    stat = mosum_statistic(x, gl, gr, var_est_method, boundary_extension)
    thr = critical_value(n, gl, gr, alpha)
    exceed = np.where(np.isnan(stat), np.nan, (stat > thr).astype(float))
    if not boundary_extension and n - gr >= 0:
        exceed[n - gr] = 0.0  # package position n - G_right + 1
    cpts: list[int] = []
    if criterion == "epsilon":
        counts = _run_counts(exceed)
        min_size = max(1.0, (g_min + g_max) / 2.0 * epsilon)
        d = np.diff(counts)
        with np.errstate(invalid="ignore"):
            ends = list(np.flatnonzero(d <= -min_size) + 1)  # positions from one
        begins = [int(e - counts[e - 1] + 1) for e in ends]
        if not boundary_extension:
            # Manual adjustment of the right and left borders (mosum.R).
            p = n - gr
            if p >= 1 and exceed[p - 1] == 1.0 and p not in ends:
                last_begin = int(p - counts[p - 1] + 1)
                seg = stat[last_begin - 1 : p]
                highest = int(np.nanargmax(seg)) + last_begin
                if highest - last_begin >= min_size / 2:
                    ends.append(p)
                    begins.append(last_begin)
            if exceed[gl - 1] == 1.0 and gl not in begins:
                with np.errstate(invalid="ignore"):
                    drops = np.flatnonzero(d < 0)
                if drops.size:
                    first_end = int(drops[0]) + 1
                    seg = stat[gl - 1 : first_end]
                    highest = int(np.nanargmax(seg)) + gl
                    if first_end - highest >= min_size / 2:
                        ends.insert(0, first_end)
                        begins.insert(0, gl)
        for b, e in zip(begins, ends, strict=True):
            seg = stat[b - 1 : e]
            if np.all(np.isnan(seg)):
                continue
            cpts.append(int(b + np.nanargmax(seg)))
    elif criterion == "eta":
        with np.errstate(invalid="ignore"):
            d = np.diff(stat)
            local_max = np.zeros(n, dtype=bool)
            local_max[1:-1] = (d[1:] < 0) & (d[:-1] > 0)
        if not boundary_extension and n - gr >= 1:
            local_max[n - gr - 1] = True
        candidates = np.flatnonzero((exceed == 1.0) & local_max) + 1
        cpts = _eta_criterion(candidates, stat, eta, gl, gr)
    else:
        raise ValueError(f"Unknown criterion {criterion!r}")
    cpts_arr = np.asarray(cpts, dtype=int)
    pvals = p_value(stat[cpts_arr - 1], n, gl, gr) if cpts_arr.size else np.array([])
    return MosumResult(
        cpts=cpts_arr,
        candidates=np.unique(cpts_arr),
        bandwidths=[(gl, gr)],
        p_values=pvals,
        stat=stat,
        threshold=thr,
    )


# ---------------------------------------------------------------------------
# Bandwidths (bandwidth.R)
# ---------------------------------------------------------------------------


def default_bandwidths(
    n: int,
    d_min: float = 10,
    g_min: float = 10,
    g_max: float | None = None,
    p: int = 1,
) -> list[int]:
    """``bandwidths.default``: Fibonacci-like grid from ``G_0`` to ``G_max``."""
    if g_max is None:
        g_max = min(n / 2.0, n ** (2.0 / 3.0))
    g0 = max(p, g_min, round(2.0 / 3.0 * d_min))  # R and Python round to even
    grid = [g0, g0]
    while grid[-2] + grid[-1] <= g_max:
        grid.append(grid[-2] + grid[-1])
    return [int(g) for g in grid[1:]]


def multiscale_grid(
    bandwidths: list[int], max_unbalance: float = 4.0
) -> list[tuple[int, int]]:
    """``multiscale.grid`` with ``method = 'cartesian'``."""
    out = []
    for g_left in bandwidths:
        for g_right in bandwidths:
            if max(g_left, g_right) / min(g_left, g_right) <= max_unbalance:
                out.append((int(g_left), int(g_right)))
    return out


# ---------------------------------------------------------------------------
# Multiscale procedure with bottom-up merging (bottom_up.R)
# ---------------------------------------------------------------------------


def multiscale_bottom_up(
    x: np.ndarray,
    bandwidths: list[int],
    *,
    alpha: float = 0.1,
    eta: float = 0.4,
    var_est_method: str = "mosum",
    boundary_extension: bool = True,
) -> MosumResult:
    """``multiscale.bottomUp`` (JSS Algorithm 1; Messer et al., 2014)."""
    cpts_all: list[int] = []
    g_all: list[int] = []
    pv_all: list[float] = []
    for g in bandwidths:
        res = mosum_single(
            x,
            g,
            g,
            alpha=alpha,
            criterion="eta",
            eta=eta,
            var_est_method=var_est_method,
            boundary_extension=boundary_extension,
        )
        cpts_all.extend(int(c) for c in res.cpts)
        g_all.extend([int(g)] * res.cpts.size)
        pv_all.extend(float(v) for v in res.p_values)
    points: list[int] = []
    pvals: list[float] = []
    for p, g, pv in zip(cpts_all, g_all, pv_all, strict=True):
        if not points or min(abs(p - q) for q in points) >= eta * g:
            points.append(p)
            pvals.append(pv)
    order = np.argsort(points, kind="stable")
    return MosumResult(
        cpts=np.asarray(points, dtype=int)[order],
        candidates=np.unique(np.asarray(cpts_all, dtype=int)),
        bandwidths=[(int(g), int(g)) for g in bandwidths],
        p_values=np.asarray(pvals, dtype=float)[order],
    )


# ---------------------------------------------------------------------------
# Multiscale procedure with localised pruning (local_prune.R, exhaust_bic.*)
# ---------------------------------------------------------------------------


def multiscale_local_prune(
    x: np.ndarray,
    grid: list[tuple[int, int]],
    *,
    alpha: float = 0.1,
    criterion: str = "eta",
    eta: float = 0.4,
    epsilon: float = 0.2,
    rule: str = "pval",
    penalty: str = "log",
    pen_exp: float = 1.01,
    var_est_method: str = "mosum",
    boundary_extension: bool = True,
) -> MosumResult:
    """``multiscale.localPrune`` (JSS Algorithm 2; Cho and Kirch, 2022)."""
    rows = []  # cpt, G_left, G_right, G_left + G_right, p-value, jump
    for g1, g2 in grid:
        res = mosum_single(
            x,
            g1,
            g2,
            alpha=alpha,
            criterion=criterion,
            eta=eta,
            epsilon=epsilon,
            var_est_method=var_est_method,
            boundary_extension=boundary_extension,
        )
        for c, pv in zip(res.cpts, res.p_values, strict=True):
            jump = res.stat[c - 1] * math.sqrt(g1 + g2) / math.sqrt(g1 * g2)
            rows.append((int(c), g1, g2, g1 + g2, float(pv), float(jump)))
    if not rows:
        return MosumResult(
            cpts=np.array([], dtype=int),
            candidates=np.array([], dtype=int),
            bandwidths=list(grid),
        )
    all0 = np.asarray(rows, dtype=float)
    all0 = all0[np.argsort(all0[:, 0], kind="stable")]
    all_cpts = _dup_merge(all0)
    # Residual sums of squares are shift-invariant; centring avoids
    # cancellation in the cumulative sums.
    est = _local_prune(x - x.mean(), all_cpts, rule, penalty == "log", pen_exp)
    return MosumResult(
        cpts=np.asarray(est, dtype=int),
        candidates=all_cpts[:, 0].astype(int),
        bandwidths=list(grid),
    )


def _dup_merge(all_cpts: np.ndarray) -> np.ndarray:
    """``dup.merge``: one row per location, smallest p-value then G sum."""
    out = []
    for k in np.unique(all_cpts[:, 0]):
        ind = np.flatnonzero(all_cpts[:, 0] == k)
        ind_min = ind[all_cpts[ind, 4] == all_cpts[ind, 4].min()]
        if ind_min.size > 1:
            ind_min = ind_min[[int(np.argmin(all_cpts[ind_min, 3]))]]
        out.append(all_cpts[ind_min[0]])
    return np.asarray(out)


def _local_env(j, est_ind, all_cpts, current, ac):
    """``local.env`` with candidate indices counted from one."""
    cpt, g_left, g_right = all_cpts[:, 0], all_cpts[:, 1], all_cpts[:, 2]
    li_final = ri_final = True
    smaller = [e for e in est_ind if e < j]
    li = max(smaller) if smaller else 0
    if j > 1:
        ind = [i for i in range(li + 1, j) if i in current]
        ok = [
            i
            for i in ind
            if cpt[j - 1] - cpt[i - 1] >= max(g_left[j - 1], g_right[i - 1])
        ]
        li_tmp = max(ok) if ok else li
        if li_tmp > li:
            li, li_final = li_tmp, False
    larger = [e for e in est_ind if e > j]
    ri = min(larger) if larger else ac + 1
    if j < ac:
        ind = [i for i in range(j + 1, ri) if i in current]
        ok = [
            i
            for i in ind
            if cpt[i - 1] - cpt[j - 1] >= max(g_right[j - 1], g_left[i - 1])
        ]
        ri_tmp = min(ok) if ok else ri
        if ri_tmp < ri:
            ri, ri_final = ri_tmp, False
    return li, li_final, ri, ri_final


def _env_size(j, est_ind, all_cpts, current, ac, pool_set) -> int:
    """Number of active candidates in the local environment of ``j``."""
    li, _, ri, _ = _local_env(j, est_ind, all_cpts, current, ac)
    return sum(1 for i in range(li + 1, ri) if i in pool_set)


def _extract_sub(bounds: list[int], x: np.ndarray) -> np.ndarray:
    """``extract_sub``: (start, end, sum, sum of squares) between bounds."""
    cs = np.concatenate(([0.0], np.cumsum(x)))
    cs2 = np.concatenate(([0.0], np.cumsum(x * x)))
    b = np.asarray(bounds, dtype=int)
    return np.column_stack(
        (b[:-1] + 1, b[1:], cs[b[1:]] - cs[b[:-1]], cs2[b[1:]] - cs2[b[:-1]])
    ).astype(float)


def _local_prune(x, all_cpts, rule, log_penalty, pen_exp) -> list[int]:
    """``local.prune`` (JSS Algorithm 2, steps 1-6)."""
    n = x.shape[0]
    ac = all_cpts.shape[0]
    cpt = all_cpts[:, 0].astype(int)
    cand_used = np.zeros(ac + 1, dtype=bool)  # index 0 unused
    bounds = np.concatenate(([0], cpt, [n]))
    sums = _extract_sub(list(bounds), x)  # rows 1..ac+1 of the package
    min_cost = float(
        np.sum(sums[:, 3] - sums[:, 2] ** 2 / (sums[:, 1] - sums[:, 0] + 1))
    )
    idx = np.arange(1, ac + 1)
    pv, gsum, g1, g2, jump = (all_cpts[:, c] for c in (4, 3, 1, 2, 5))
    if rule == "pval":
        order = np.lexsort((g2, g1, gsum, pv))
    elif rule == "jump":
        order = np.lexsort((g2, g1, gsum, -jump))
    else:
        raise ValueError(f"Unknown rule {rule!r}")
    rule_seq = [int(i) for i in idx[order]]
    pool = list(range(1, ac + 1))
    current = set(pool)
    est_ind: list[int] = []
    est_cpts: list[int] = []
    warned = False

    while pool:
        j = rule_seq[0]
        adj = 0.0
        li, li_final, ri, ri_final = _local_env(j, est_ind, all_cpts, current, ac)
        pool_set = set(pool)
        cand_ind = [i for i in range(li + 1, ri) if i in pool_set]
        cand = [int(cpt[i - 1]) for i in cand_ind]
        middle = [int(sums[r - 1, 1]) for r in range(li + 1, ri) if not cand_used[r]]
        bounds_tmp = [int(sums[li, 0]) - 1, *middle, int(sums[ri - 1, 1])]
        sub_sums = _extract_sub(bounds_tmp, x)
        do_exhaustive = True
        if len(cand) > _THRESH_MANUAL_MERGING:
            cand_rule_seq = [r for r in rule_seq if r in set(cand_ind)]
            sizes = [len(cand)] + [
                _env_size(jj, est_ind, all_cpts, current, ac, pool_set)
                for jj in cand_rule_seq[1 : len(cand)]
            ]
            small = [i for i, s in enumerate(sizes) if s <= _THRESH_MANUAL_MERGING]
            if small:
                rule_tmp = cand_rule_seq[small[0]]
                star = rule_seq.index(rule_tmp)
                rule_seq[star], rule_seq[0] = rule_seq[0], rule_tmp
                do_exhaustive = False
            else:
                sizes = [len(cand)] + [
                    _env_size(jj, est_ind, all_cpts, current, ac, pool_set)
                    for jj in rule_seq[1:]
                ]
                small = [i for i, s in enumerate(sizes) if s <= _THRESH_MANUAL_MERGING]
                if small:
                    star = small[0]
                    rule_tmp = rule_seq[star]
                    rule_seq[star], rule_seq[0] = rule_seq[0], rule_tmp
                    do_exhaustive = False
                else:
                    while len(cand) > _THRESH_MANUAL_MERGING:
                        if not warned:
                            warnings.warn(
                                f"{len(cand)} conflicting candidates, thinning "
                                "manually (as the R package mosum).",
                                UserWarning,
                                stacklevel=4,
                            )
                            warned = True
                        k = cand[int(np.argmin(np.diff(cand)))]
                        row = int(np.flatnonzero(sub_sums[:, 1] == k)[0])
                        a, b = sub_sums[row].copy(), sub_sums[row + 1].copy()
                        la, lb = a[1] - a[0] + 1, b[1] - b[0] + 1
                        adj += (
                            la * lb / (b[1] - a[0] + 1) * (a[2] / la - b[2] / lb) ** 2
                        )
                        sub_sums[row + 1, 0] = a[0]
                        sub_sums[row + 1, 2:4] += a[2:4]
                        sub_sums = np.delete(sub_sums, row, axis=0)
                        cand.remove(k)
                        k_ind = int(np.flatnonzero(cpt == k)[0]) + 1
                        cand_ind = [i for i in cand_ind if i != k_ind]
                        pool = [i for i in pool if i != k_ind]
                        rule_seq = [i for i in rule_seq if i != k_ind]
                        cand_used[k_ind] = True
                        pool_set = set(pool)
        if not do_exhaustive:
            continue
        chosen, costs = _exhaust_sc(
            cand, sub_sums, pen_exp, log_penalty, n, len(current), min_cost
        )
        est_cpts.extend(chosen)
        chosen_set = set(chosen)
        cur_est = [i for i in range(1, ac + 1) if cpt[i - 1] in chosen_set]
        est_ind.extend(cur_est)
        rm = {j, *cur_est}
        if cur_est:
            lo, hi = min(cur_est), max(cur_est)
            rm.update(i for i in cand_ind if lo <= i <= hi)
            if li_final:
                rm.update(i for i in cand_ind if i <= hi)
            if ri_final:
                rm.update(i for i in cand_ind if i >= lo)
        pool = [i for i in pool if i not in rm]
        for i in rm:
            cand_used[i] = True
        rule_seq = [i for i in rule_seq if i not in rm]
        current = set(pool) | set(est_ind)
        active = [c in {int(cpt[i - 1]) for i in current} for c in cand]
        ind_star = sum(1 << b for b, on in enumerate(active) if on)
        full = (1 << len(cand)) - 1
        min_cost = min_cost + adj - costs(full) + costs(ind_star)
    return sorted(est_cpts)


def _bits(combos: np.ndarray, m: int) -> np.ndarray:
    return ((combos[:, None] >> np.arange(m)) & 1).astype(bool)


def _batch_costs(combos: np.ndarray, sub_sums: np.ndarray) -> np.ndarray:
    """``get_local_costs`` for many combinations (bit j: cut after row j)."""
    m = sub_sums.shape[0] - 1
    a_tot = float(sub_sums[:, 3].sum())
    pb = np.concatenate(([0.0], np.cumsum(sub_sums[:, 2])))
    pc = np.concatenate(([0.0], np.cumsum(sub_sums[:, 1] - sub_sums[:, 0] + 1.0)))
    out = np.empty(combos.shape[0])
    rows = np.arange(m + 1)
    for s in range(0, combos.shape[0], _CHUNK):
        c = combos[s : s + _CHUNK]
        ends = np.ones((c.shape[0], m + 1), dtype=bool)
        if m:
            ends[:, :m] = _bits(c, m)
        last = np.maximum.accumulate(np.where(ends, rows, -1), axis=1)
        prev = np.concatenate((np.full((c.shape[0], 1), -1), last[:, :-1]), axis=1)
        db = pb[rows + 1][None, :] - pb[prev + 1]
        dc = pc[rows + 1][None, :] - pc[prev + 1]
        with np.errstate(invalid="ignore", divide="ignore"):
            contrib = np.where(ends, db * db / dc, 0.0)
        out[s : s + _CHUNK] = a_tot - contrib.sum(axis=1)
    return out


@lru_cache(maxsize=2)
def _level_indices(m: int) -> tuple[np.ndarray, ...]:
    """Combinations of ``m`` bits grouped by number of set bits, increasing."""
    combos = np.arange(1 << m, dtype=np.int64)
    popcount = np.zeros(1 << m, dtype=np.uint8)
    for b in range(m):
        popcount += ((combos >> b) & 1).astype(np.uint8)
    order = np.argsort(popcount, kind="stable")
    bounds = np.searchsorted(popcount[order], np.arange(m + 2))
    return tuple(order[bounds[i] : bounds[i + 1]] for i in range(m + 1))


def _exhaust_sc(cand, sub_sums, strength, log_penalty, n, auc, min_cost):
    """``exhaust_sc`` (JSS Algorithm 2, step 4; Cho and Kirch, PrunAlg).

    Vectorised over the combinations of one level; the flags, the visit order
    of the final sets and the strict comparisons are those of the C++ code.
    Returns the chosen change points and a function giving the local cost of
    a combination (computed on demand if the search did not evaluate it).
    """
    m = len(cand)
    size = 1 << m
    n_half = n / 2.0
    pen = math.log(n) ** strength if log_penalty else float(n) ** strength
    inf = np.inf
    min_cost_local = float(
        np.sum(
            sub_sums[:, 3] - sub_sums[:, 2] ** 2 / (sub_sums[:, 1] - sub_sums[:, 0] + 1)
        )
    )
    flag = np.ones(size, dtype=bool)
    sc = np.full(size, inf)
    cost = np.full(size, inf)
    num = np.full(size, -1, dtype=np.int16)
    cost[size - 1] = min_cost_local
    with np.errstate(divide="ignore"):
        sc[size - 1] = n_half * np.log(min_cost / n) + auc * pen
    num[size - 1] = m

    def evaluate(combos: np.ndarray, n_cpts) -> None:
        todo = combos[np.isinf(cost[combos])]
        if todo.size == 0:
            return
        todo = np.unique(todo)
        c = _batch_costs(todo, sub_sums)
        cost[todo] = c
        num[todo] = n_cpts if np.ndim(n_cpts) == 0 else n_cpts
        child_cost = min_cost - min_cost_local + c
        with np.errstate(divide="ignore", invalid="ignore"):
            sc[todo] = n_half * np.log(child_cost / n) + (auc - m + num[todo]) * pen

    levels = _level_indices(m)
    finals: list[np.ndarray] = []
    m_star = m
    level = m
    while level > 0:
        parents = levels[level]
        unflagged = parents[~flag[parents]]
        for b in range(m):
            sel = unflagged[(unflagged >> b) & 1 == 1]
            if sel.size:
                children = sel ^ (1 << b)
                flag[children] = False
        flagged = parents[flag[parents]]
        if flagged.size == 0:
            break
        finals.append(flagged)
        m_star = min(m_star, level)
        snapshot = flag.copy()
        for b in range(m):
            par = flagged[(flagged >> b) & 1 == 1]
            if par.size == 0:
                continue
            children = par ^ (1 << b)
            keep = snapshot[children]
            par, children = par[keep], children[keep]
            evaluate(children, level - 1)
            beaten = sc[par] < sc[children]
            flag[children[beaten]] = False
        level -= 1
    if not np.isinf(cost[0]) and flag[0]:
        finals.append(np.array([0], dtype=np.int64))
        m_star = 0

    best, min_sc = 0, inf

    def consider(jj: int, n_cpts: int) -> None:
        nonlocal best, min_sc
        if np.isinf(cost[jj]):
            evaluate(np.array([jj], dtype=np.int64), n_cpts)
        if sc[jj] < min_sc:
            min_sc, best = sc[jj], jj

    # The final sets in the order of the C++ code, restricted to the sizes it
    # considers (their sizes are fixed before this loop).
    ordered = np.concatenate(finals) if finals else np.array([], dtype=np.int64)
    sizes = num[ordered]
    for j in ordered[(sizes >= m_star) & (sizes <= m_star + 2)]:
        j = int(j)
        if sc[j] < min_sc:
            min_sc, best = sc[j], j
        if num[j] >= 1:
            left = 1 << (j.bit_length() - 1)  # setBitNumber
            right = (j & -j) if num[j] >= 2 else left
            consider(j - left, int(num[j]) - 1)
            if num[j] >= 2:
                consider(j - right, int(num[j]) - 1)
                consider(j - left - right, int(num[j]) - 2)

    chosen = [int(cand[b]) for b in range(m) if best & (1 << b)]

    def costs(combo: int) -> float:
        if np.isinf(cost[combo]):
            cost[combo] = _batch_costs(np.array([combo], dtype=np.int64), sub_sums)[0]
        return float(cost[combo])

    return chosen, costs
