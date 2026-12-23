# SPDX-License-Identifier: AGPL-3.0-only AND GPL-2.0-or-later
"""Bagel engine: one sequential analysis with at most one change.

NumPy port of the shared C++ core of bagel-changepoint 1.8.2
(``bagel.h``, ``theorem_1.h`` to ``theorem_4.h``, ``prune.h``,
``normal_density.cpp``, ``location_scale_t_density.cpp``),
https://github.com/zoeyyang404/bagel-changepoint (commit ``352ed03``),
Copyright (C) D. Grose, Z. Yang and P. Fearnhead, distributed under the GNU
General Public License, version 2 or (at your option) any later version. See
the ``LICENSE`` file of this directory.

The C++ core keeps a list of particles and calls user functions for the
feature vectors, priors and transforms; this port keeps the change particles
in arrays and asks a model object for those quantities, for every particle at
once. Only the default merging strategy of the package (``pruning="bagel"``)
and its uniform prior on the change location given a change (``p = 1``, the
only case the core implements) are ported.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.special import digamma, erf, gammaln

__all__ = ["BagelEngine", "LinearModel", "MeanModel", "SlopeModel", "exact_posterior"]

_LOG_2PI = math.log(2.0 * math.pi)


class LinearModel:
    """Linear model ``y_t = a_t' beta + b_{t,tau}' gamma + sigma eps_t``.

    Time ``t`` counts the points of the analysis from 1; ``tau = k`` means a
    change that begins at point ``k + 1``. The change parameters ``gamma``
    have the prior ``N(0, sigma**2 * change_scale * I)``, independent of
    ``beta`` (Section 2.1.2 of the paper, first prior of Example 1; the prior
    of the paper's application, Section 4).
    """

    d1: int
    d2: int

    def __init__(self, change_scale: float) -> None:
        self.change_scale = float(change_scale)

    def base_features(self, t: int) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def change_features(self, t: int, taus: np.ndarray) -> np.ndarray:
        raise NotImplementedError  # pragma: no cover

    def transforms(self, taus: np.ndarray) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def joint_prior(self, mu_base, S_base, t: int):
        """Prior of ``(beta, gamma)`` for a change at ``t - 1`` (``prior(t)``)."""
        d1, d2 = self.d1, self.d2
        mu = np.zeros(d1 + d2)
        mu[:d1] = mu_base
        S = np.zeros((d1 + d2, d1 + d2))
        S[:d1, :d1] = S_base
        S[d1:, d1:] = self.change_scale * np.eye(d2)
        return mu, S

    def reanchor(self, mu, S, tau: int, t_end: int):
        """Post-change parameters as the base parameters of the next analysis."""
        return mu, S


class MeanModel(LinearModel):
    """Change in mean (Example 1): ``a_t = 1``, ``b_{t,tau} = 1{t > tau}``.

    The merging criterion compares the post-change mean ``beta + gamma``.
    """

    d1 = 1
    d2 = 1

    def base_features(self, t):
        return np.ones(1)

    def change_features(self, t, taus):
        return np.ones((taus.shape[0], 2))

    def transforms(self, taus):
        return np.ones((taus.shape[0], 1, 2))


class SlopeModel(LinearModel):
    """Change in level and slope (Example 2; model of Section 4 without seasons).

    ``a_t = (1, (t - 1) / s)`` and ``b_{t,tau} = (1, (t - tau) / s)`` after
    the change, with ``s = time_scale``. The merging criterion compares the
    post-change line: its level at the first point after the change and its
    slope.
    """

    d1 = 2
    d2 = 2

    def __init__(self, change_scale: float, time_scale: float) -> None:
        super().__init__(change_scale)
        self.time_scale = float(time_scale)

    def base_features(self, t):
        return np.array([1.0, (t - 1) / self.time_scale])

    def change_features(self, t, taus):
        s = self.time_scale
        H = np.empty((taus.shape[0], 4))
        H[:, 0] = 1.0
        H[:, 1] = (t - 1) / s
        H[:, 2] = 1.0
        H[:, 3] = (t - taus) / s
        return H

    def transforms(self, taus):
        s = self.time_scale
        A = np.zeros((taus.shape[0], 2, 4))
        A[:, 0, 0] = 1.0
        A[:, 0, 1] = taus / s
        A[:, 0, 2] = 1.0
        A[:, 0, 3] = 1.0 / s
        A[:, 1, 1] = 1.0
        A[:, 1, 3] = 1.0
        return A

    def reanchor(self, mu, S, tau, t_end):
        # Level of the post-change line at point t_end + 1 (first point of the
        # next analysis), and its slope.
        R = np.array([[1.0, (t_end - tau) / self.time_scale], [0.0, 1.0]])
        return R @ mu, R @ S @ R.T


def _log_predictive(e, q, sigma, nu, iota):
    """``theorem_4.h``: log predictive density of the residual ``e``."""
    if sigma is not None:
        var = sigma * sigma * q
        return -0.5 * e * e / var - 0.5 * _LOG_2PI - 0.5 * np.log(var)
    df = 2.0 * nu
    scale = np.sqrt((iota / nu) * q)
    z = e / scale
    return (
        gammaln(0.5 * (df + 1.0))
        - gammaln(0.5 * df)
        - 0.5 * np.log(df * math.pi)
        - 0.5 * (df + 1.0) * np.log1p(z * z / df)
        - np.log(scale)
    )


def _normal_cdf(x):
    return 0.5 * (1.0 + erf(x / math.sqrt(2.0)))


def _gaussian_kl(mu_i, S_i, mu_j, S_j, scale_inv):
    """``prune.h``, ``gaussian_kl`` (``scale_inv`` = 1 / sigma**2)."""
    S_j_inv = np.linalg.inv(S_j)
    k = S_i.shape[-1]
    d = mu_j - mu_i
    trace = np.einsum("nij,nji->n", S_j_inv, S_i) - k
    quad = np.einsum("ni,nij,nj->n", d, S_j_inv, d)
    logdet = np.linalg.slogdet(S_j)[1] - np.linalg.slogdet(S_i)[1]
    return trace, quad * scale_inv, logdet


def _merge_distances(m, C, logw, sigma, nu, iota):
    """Weighted total variation of each pair of neighbouring change particles.

    ``prune.h``, ``total_variation``: for the particles ``a = 0 .. N - 2`` and
    ``b = a + 1``, ``w_a * TV(theta_a, theta_b)`` (equation (1) of the paper):
    exact for a one-dimensional ``theta`` with known variance (Proposition 1),
    otherwise Pinsker's bound ``sqrt(KL / 2)`` with the Gaussian (Lemma 2.5)
    or normal-inverse-gamma (Lemma 2.6) divergence.
    """
    mi, Ci, mj, Cj = m[:-1], C[:-1], m[1:], C[1:]
    if sigma is not None and m.shape[1] == 1:
        m_i, m_j = mi[:, 0], mj[:, 0]
        V_i = sigma * sigma * Ci[:, 0, 0]
        V_j = sigma * sigma * Cj[:, 0, 0]
        equal = np.abs(V_j - V_i) < 1e-12
        with np.errstate(divide="ignore", invalid="ignore"):
            s = np.sqrt(0.5 * (V_i + V_j))
            tv_equal = 2.0 * _normal_cdf(np.abs(m_i - m_j) / (2.0 * s)) - 1.0
            diff = np.where(equal, 1.0, V_j - V_i)
            aa = m_i * V_j - m_j * V_i
            bb = np.sqrt(V_i * V_j) * np.sqrt(
                (m_i - m_j) ** 2 + (V_j - V_i) * np.log(V_j / V_i)
            )
            c1 = (aa - bb) / diff
            c2 = (aa + bb) / diff
            lo, hi = np.minimum(c1, c2), np.maximum(c1, c2)
            tv_other = np.abs(
                _normal_cdf((hi - m_i) / np.sqrt(V_i))
                - _normal_cdf((lo - m_i) / np.sqrt(V_i))
                + _normal_cdf((lo - m_j) / np.sqrt(V_j))
                - _normal_cdf((hi - m_j) / np.sqrt(V_j))
            )
        tv = np.where(equal, tv_equal, tv_other)
    elif sigma is not None:
        trace, quad, logdet = _gaussian_kl(mi, Ci, mj, Cj, 1.0 / (sigma * sigma))
        kl = 0.5 * (trace + quad + logdet)
        tv = np.sqrt(0.5 * np.maximum(kl, 0.0))
    else:
        nu_i, nu_j, io_i, io_j = nu[:-1], nu[1:], iota[:-1], iota[1:]
        trace, quad, logdet = _gaussian_kl(mi, Ci, mj, Cj, nu_i / io_i)
        kl = (
            0.5 * (trace + quad + logdet)
            + nu_j * np.log(io_i / io_j)
            - (gammaln(nu_i) - gammaln(nu_j))
            + (nu_i - nu_j) * digamma(nu_i)
            - (io_i - io_j) * (nu_i / io_i)
        )
        tv = np.sqrt(0.5 * np.maximum(kl, 0.0))
    return np.exp(logw[:-1]) * tv


class BagelEngine:
    """Posterior of whether and when one change occurred (Algorithm 1).

    Parameters
    ----------
    model : LinearModel
        Features, change prior and merging transform.
    mu_base, S_base : np.ndarray
        Prior mean and scaled covariance (``sigma**2`` factored out) of the
        base parameters ``beta``.
    p0 : float
        Prior probability of no change, constant over time.
    max_particles : int
        Particle budget, the no-change particle included (as in the package).
    sigma : float or None
        Known noise standard deviation, or None for an unknown variance with
        the inverse-gamma prior ``IG(nu, iota)``.
    nu, iota : float
        Inverse-gamma prior of an unknown variance.
    """

    def __init__(self, model, mu_base, S_base, p0, max_particles, sigma, nu, iota):
        self.model = model
        self.mu_base = np.asarray(mu_base, dtype=np.float64)
        self.S_base = np.asarray(S_base, dtype=np.float64)
        self.p0 = float(p0)
        self.max_particles = int(max_particles)
        self.sigma = None if sigma is None else float(sigma)
        self.t = 1
        # No-change particle.
        self.mu0 = self.mu_base.copy()
        self.S0 = self.S_base.copy()
        self.nu0 = float(nu)
        self.iota0 = float(iota)
        self.logw0 = 0.0
        # Change particles, oldest first.
        D = model.d1 + model.d2
        self.taus = np.zeros(0, dtype=np.int64)
        self.logw = np.zeros(0)
        self.mu = np.zeros((0, D))
        self.S = np.zeros((0, D, D))
        self.nu = np.zeros(0)
        self.iota = np.zeros(0)
        self.ratios: list[np.ndarray] = []

    def _extend(self, t):
        """Theorem 2.2 (``theorem_2.h``): posterior given a change at ``t - 1``."""
        d1 = self.model.d1
        mu_p, S_p = self.model.joint_prior(self.mu_base, self.S_base, t)
        Sbb, Sbg = S_p[:d1, :d1], S_p[:d1, d1:]
        B = Sbg.T @ np.linalg.inv(Sbb)
        S = np.empty_like(S_p)
        S[:d1, :d1] = self.S0
        S[d1:, :d1] = B @ self.S0
        S[:d1, d1:] = (B @ self.S0).T
        S[d1:, d1:] = S_p[d1:, d1:] + B @ (self.S0 - Sbb) @ B.T
        mu = np.concatenate([self.mu0, mu_p[d1:] + B @ (self.mu0 - mu_p[:d1])])
        return mu, S

    def update(self, y: float) -> float:
        """Ingest one point; return ``log w0``, the log no-change probability."""
        t, y = self.t, float(y)
        sigma = self.sigma
        if t > 1:
            # Theorem 2.1 (theorem_1.h): prior reweighting and the new particle.
            mu_new, S_new = self._extend(t)
            if t == 2:
                logw_new = math.log1p(-self.p0)
                self.logw0 = math.log(self.p0)
            else:
                logw_new = (
                    self.logw0
                    + math.log1p(-self.p0)
                    - math.log(self.p0)
                    - math.log(t - 1)
                )
                self.logw += math.log(t - 2) - math.log(t - 1)
            self.taus = np.append(self.taus, t - 1)
            self.logw = np.append(self.logw, logw_new)
            self.mu = np.concatenate([self.mu, mu_new[None]])
            self.S = np.concatenate([self.S, S_new[None]])
            self.nu = np.append(self.nu, self.nu0)
            self.iota = np.append(self.iota, self.iota0)
            self.ratios.append(np.ones(1))

        # Theorems 2.4 then 2.3 (theorem_4.h, theorem_3.h), no-change particle.
        h = self.model.base_features(t)
        Sh = self.S0 @ h
        q0 = float(h @ Sh) + 1.0
        e0 = y - float(h @ self.mu0)
        lp0 = float(_log_predictive(e0, q0, sigma, self.nu0, self.iota0))
        self.mu0 = self.mu0 + Sh * (e0 / q0)
        self.S0 = self.S0 - np.outer(Sh, Sh) / q0
        if sigma is None:
            self.nu0 += 0.5
            self.iota0 += 0.5 * e0 * e0 / q0

        if t == 1:
            self.logw0 = math.log(self.p0)
            self.t = 2
            return self.logw0

        self.logw0 += lp0
        # Same for every change particle.
        H = self.model.change_features(t, self.taus)
        SH = np.einsum("nij,nj->ni", self.S, H)
        q = np.einsum("ni,ni->n", H, SH) + 1.0
        e = y - np.einsum("ni,ni->n", H, self.mu)
        self.logw = self.logw + _log_predictive(e, q, sigma, self.nu, self.iota)
        self.mu = self.mu + SH * (e / q)[:, None]
        self.S = self.S - np.einsum("ni,nj->nij", SH, SH) / q[:, None, None]
        if sigma is None:
            self.nu = self.nu + 0.5
            self.iota = self.iota + 0.5 * e * e / q

        # Normalisation (bagel.h).
        all_logw = np.concatenate([[self.logw0], self.logw])
        if np.any(np.isnan(all_logw)) or np.any(all_logw == np.inf):
            raise FloatingPointError("non-finite particle log weight")
        top = all_logw.max()
        if not np.isfinite(top):
            raise FloatingPointError("all particle weights are zero")
        log_total = math.log(float(np.exp(all_logw - top).sum()))
        self.logw0 = (self.logw0 - top) - log_total
        self.logw = (self.logw - top) - log_total

        self._merge()
        self.t = t + 1
        return self.logw0

    def _merge(self):
        """Merging step of Algorithm 1 (``prune.h``, ``pruning="bagel"``)."""
        n = self.taus.shape[0]
        if n + 1 <= self.max_particles or n + 1 <= 3:
            return
        A = self.model.transforms(self.taus)
        m = np.einsum("nkd,nd->nk", A, self.mu)
        C = np.einsum("nkd,nde,nle->nkl", A, self.S, A)
        crit = _merge_distances(m, C, self.logw, self.sigma, self.nu, self.iota)
        i = int(np.argmin(crit))
        a, b = i, i + 1
        la, lb = self.logw[a], self.logw[b]
        if la == -np.inf and lb == -np.inf:
            combined = -np.inf
            ra, rb = self.ratios[a] * 0.0, self.ratios[b] * 0.0
        else:
            combined = max(la, lb) + math.log1p(math.exp(min(la, lb) - max(la, lb)))
            ra = self.ratios[a] * math.exp(la - combined)
            rb = self.ratios[b] * math.exp(lb - combined)
        self.ratios[b] = np.concatenate([ra, rb])
        self.logw[b] = combined
        keep = np.ones(n, dtype=bool)
        keep[a] = False
        self.taus = self.taus[keep]
        self.logw = self.logw[keep]
        self.mu = self.mu[keep]
        self.S = self.S[keep]
        self.nu = self.nu[keep]
        self.iota = self.iota[keep]
        del self.ratios[a]

    def location_weights(self) -> np.ndarray:
        """Weights of the change locations ``tau = 1 .. t - 1`` (recovered)."""
        if not self.ratios:
            return np.zeros(0)
        return np.concatenate(
            [math.exp(lw) * r for lw, r in zip(self.logw, self.ratios, strict=True)]
        )

    def map_location(self) -> int | None:
        """Conditional MAP of ``tau`` (first maximum), None without candidates."""
        weights = self.location_weights()
        if weights.size == 0 or not np.any(weights > 0):
            return None
        return int(np.argmax(weights)) + 1


def exact_posterior(model, mu_base, S_base, nu, iota, y, tau):
    """Posterior of the parameters given a change at ``tau`` (exact, no merging).

    Base updates over the first ``tau`` points, the extension of Theorem 2.2,
    then the change model over the others. Returns the mean, the scaled
    covariance and the inverse-gamma parameters.
    """
    mu = np.asarray(mu_base, dtype=np.float64).copy()
    S = np.asarray(S_base, dtype=np.float64).copy()
    nu, iota = float(nu), float(iota)
    d1 = model.d1
    for t in range(1, len(y) + 1):
        if t == tau + 1:
            mu_p, S_p = model.joint_prior(mu_base, S_base, t)
            Sbb, Sbg = S_p[:d1, :d1], S_p[:d1, d1:]
            B = Sbg.T @ np.linalg.inv(Sbb)
            S_new = np.empty_like(S_p)
            S_new[:d1, :d1] = S
            S_new[d1:, :d1] = B @ S
            S_new[:d1, d1:] = (B @ S).T
            S_new[d1:, d1:] = S_p[d1:, d1:] + B @ (S - Sbb) @ B.T
            mu = np.concatenate([mu, mu_p[d1:] + B @ (mu - mu_p[:d1])])
            S = S_new
        if t <= tau:
            h = model.base_features(t)
        else:
            h = model.change_features(t, np.array([tau]))[0]
        Sh = S @ h
        q = float(h @ Sh) + 1.0
        e = float(y[t - 1]) - float(h @ mu)
        mu = mu + Sh * (e / q)
        S = S - np.outer(Sh, Sh) / q
        nu += 0.5
        iota += 0.5 * e * e / q
    return mu, S, nu, iota
