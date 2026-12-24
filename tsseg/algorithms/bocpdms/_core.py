# SPDX-License-Identifier: AGPL-3.0-only AND MIT
# Port of the BOCPDMS recursion of the official implementation
# (https://github.com/alan-turing-institute/bocpdms, commit f2dbdb5).
# Copyright (c) 2018 The Alan Turing Institute. MIT License, see LICENSE.
# Rewritten with NumPy for tsseg; deviations are listed in the docstring of
# ``BOCPDMSDetector``.
"""Model universe and run length recursion of BOCPDMS."""

from __future__ import annotations

import math

import numpy as np
from scipy.special import gammaln, logsumexp

__all__ = ["BVARModel", "BOCPDMSFilter"]


class BVARModel:
    """Bayesian (V)AR model with a Normal-inverse-Gamma prior (eqs. 10a-10d).

    The ``n_channels`` outputs share the error variance ``sigma^2`` (the
    diagonal matrix ``Omega`` of eq. (10b) is the identity). Output ``s`` is
    regressed on ``z_s``: an intercept and its own ``lag`` past values for a
    Bayesian autoregression (``kind="ar"``, one coefficient vector per
    channel), or an intercept and the ``lag`` past values of every channel for
    an unrestricted BVAR (``kind="var"``). The coefficients have the prior
    ``N(prior_mean * 1, sigma^2 * prior_var * I)`` given ``sigma^2``, and
    ``sigma^2 ~ InverseGamma(prior_a, prior_b)``.

    The sufficient statistics of every retained run are stored: ``gram`` is
    ``V0^-1 + sum z z'`` per regressor group (one group per channel for
    ``"ar"``, a single group shared by all channels for ``"var"``),
    ``moment`` is ``V0^-1 b0 + sum z y_s`` per channel and ``yy`` is the sum
    of squared observations.
    """

    def __init__(
        self,
        lag: int,
        kind: str,
        n_channels: int,
        prior_a: float,
        prior_b: float,
        prior_mean: float,
        prior_var: float,
    ) -> None:
        self.lag = int(lag)
        self.kind = kind
        self.d = int(n_channels)
        if kind == "ar":
            self.k = self.lag + 1
            self.n_groups = self.d
        else:
            self.k = self.lag * self.d + 1
            self.n_groups = 1
        self.a = float(prior_a)
        self.b = float(prior_b)
        self.prec0 = np.eye(self.k) / float(prior_var)
        self.mean0 = np.full(self.k, float(prior_mean))
        self.prec0_mean0 = self.prec0 @ self.mean0
        # b0' V0^-1 b0, once per channel.
        self.quad0 = float(self.mean0 @ self.prec0_mean0) * self.d

    # Regressors ---------------------------------------------------------

    def regressors(self, past: np.ndarray) -> np.ndarray:
        """Regressor vectors ``(n_groups, k)`` from the last ``lag`` points.

        ``past`` holds the most recent points first, shape ``(lag, d)``.
        """
        if self.kind == "ar":
            z = np.empty((self.d, self.k))
            z[:, 0] = 1.0
            z[:, 1:] = past[: self.lag].T
            return z
        z = np.empty((1, self.k))
        z[0, 0] = 1.0
        z[0, 1:] = past[: self.lag].reshape(-1)
        return z

    # Sufficient statistics ------------------------------------------------

    def prior_stats(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Statistics of an empty run: ``(n, gram, moment, yy)`` of size one."""
        n = np.zeros(1)
        gram = np.broadcast_to(self.prec0, (1, self.n_groups, self.k, self.k)).copy()
        moment = np.broadcast_to(self.prec0_mean0, (1, self.d, self.k)).copy()
        yy = np.zeros(1)
        return n, gram, moment, yy

    def _coefficients(self, gram: np.ndarray, moment: np.ndarray) -> np.ndarray:
        """Posterior means of the coefficients, shape ``(R, d, k)``."""
        if self.kind == "ar":
            return np.linalg.solve(gram, moment[..., None])[..., 0]
        sol = np.linalg.solve(gram[:, 0], np.swapaxes(moment, 1, 2))
        return np.swapaxes(sol, 1, 2)

    def log_predictive(
        self,
        n: np.ndarray,
        gram: np.ndarray,
        moment: np.ndarray,
        yy: np.ndarray,
        z: np.ndarray,
        y: np.ndarray,
    ) -> np.ndarray:
        """Log predictive density of ``y`` for every run, shape ``(R,)``.

        The predictive of the Normal-inverse-Gamma regression is a
        multivariate Student-t density with ``2 a_n`` degrees of freedom,
        location ``z_s' beta_n`` and scale matrix
        ``(b_n / a_n) diag(1 + z_s' gram^-1 z_s)``, where ``a_n`` and ``b_n``
        are the posterior parameters of the inverse-Gamma after ``n`` points
        of ``d`` channels.
        """
        beta = self._coefficients(gram, moment)
        # b_n = b + (b0' V0^-1 b0 + y'y - beta_n' gram beta_n) / 2
        quad = np.einsum("rsk,rsk->r", moment, beta)
        a_n = self.a + 0.5 * self.d * n
        b_n = self.b + 0.5 * (self.quad0 + yy - quad)
        b_n = np.maximum(b_n, self.b * 1e-12)
        # Leverage 1 + z' gram^-1 z per regressor group.
        w = np.linalg.solve(
            gram, np.broadcast_to(z, gram.shape[:2] + (self.k,))[..., None]
        )
        lev = 1.0 + np.einsum("gk,rgk->rg", z, w[..., 0])
        if self.kind == "var":
            lev = np.broadcast_to(lev, (lev.shape[0], self.d))
        zs = z if self.kind == "ar" else np.broadcast_to(z, (self.d, self.k))
        resid = y[None, :] - np.einsum("sk,rsk->rs", zs, beta)
        nu = 2.0 * a_n
        scale = (b_n / a_n)[:, None] * lev
        maha = np.sum(resid * resid / scale, axis=1)
        return (
            gammaln(0.5 * (nu + self.d))
            - gammaln(0.5 * nu)
            - 0.5 * self.d * np.log(nu * math.pi)
            - 0.5 * np.sum(np.log(scale), axis=1)
            - 0.5 * (nu + self.d) * np.log1p(maha / nu)
        )

    def add_point(
        self,
        n: np.ndarray,
        gram: np.ndarray,
        moment: np.ndarray,
        yy: np.ndarray,
        z: np.ndarray,
        y: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Statistics of every run after adding the point ``(z, y)``."""
        gram = gram + np.einsum("gi,gj->gij", z, z)[None]
        zs = z if self.kind == "ar" else np.broadcast_to(z, (self.d, self.k))
        moment = moment + (zs * y[:, None])[None]
        return n + 1.0, gram, moment, yy + float(y @ y)


class _ModelState:
    """Retained runs of one model: run lengths, joint log probabilities."""

    def __init__(self, model: BVARModel) -> None:
        self.model = model
        self.active = False
        self.start_index = model.lag
        self.n = np.zeros(0)
        self.gram = np.zeros((0, model.n_groups, model.k, model.k))
        self.moment = np.zeros((0, model.d, model.k))
        self.yy = np.zeros(0)
        self.log_joint = np.zeros(0)


class BOCPDMSFilter:
    """Joint run length and model recursion of BOCPDMS (eqs. 3-9).

    ``log_joint`` holds ``log p(y_{1:t}, r_t, m_t)`` for the retained runs of
    each model, unnormalised as in the official code; a run is identified by
    its number of points ``n = r_t + 1`` (the current point included).
    ``_log_map[t + 1]`` is ``log MAP_t`` of eq. (9), with ``MAP_t = 1`` for
    the points before the first modelled one.
    """

    def __init__(
        self,
        models: list[BVARModel],
        hazard: float,
        max_run_lengths: int,
    ) -> None:
        self.states = [_ModelState(m) for m in models]
        self.log_prior = np.full(len(models), -math.log(len(models)))
        self.log_h = math.log(hazard)
        self.log_1mh = math.log1p(-hazard)
        self.max_runs = int(max_run_lengths)
        self.max_lag = max(m.lag for m in models)
        self.min_lag = min(m.lag for m in models)
        self.history = np.zeros((0, models[0].d))
        # log MAP_t for t = -1, 0, 1, ...: stored at index t + 1. MAP of the
        # points before the first modelled one is 1 (MAP_0 = 1 in eq. 9).
        self._log_map = np.zeros(1024)
        self._n_map = 1
        self.best = None
        self.t = -1

    def _active_runs(self) -> tuple[np.ndarray, np.ndarray, list[slice]]:
        runs, vals, slices = [], [], []
        pos = 0
        for st in self.states:
            if st.active:
                runs.append(st.n)
                vals.append(st.log_joint)
                slices.append(slice(pos, pos + st.n.shape[0]))
                pos += st.n.shape[0]
            else:
                slices.append(slice(0, 0))
        if not runs:
            return np.zeros(0), np.zeros(0), slices
        return np.concatenate(runs), np.concatenate(vals), slices

    def step(self, y: np.ndarray) -> None:
        """Ingest the next point ``y`` of shape ``(d,)``."""
        self.t += 1
        t = self.t
        past = self.history[::-1]  # most recent first
        runs, vals, slices = self._active_runs()
        if vals.shape[0]:
            log_evidence = logsumexp(vals)
            # log p(r_t-1 | y) summed over the models that retain the run,
            # for the conditional model posterior of eq. (6f).
            uniq, inv = np.unique(runs, return_inverse=True)
            run_mass = np.full(uniq.shape[0], -np.inf)
            np.logaddexp.at(run_mass, inv, vals)
            log_model_post = vals - run_mass[inv]
        # Model prior renormalised over the models modelling this point.
        ready = [st.active or t >= st.start_index for st in self.states]
        log_q = self.log_prior - logsumexp(self.log_prior[ready])

        for i, st in enumerate(self.states):
            model = st.model
            if t < st.start_index:
                continue
            z = model.regressors(past)
            p_n, p_gram, p_moment, p_yy = model.prior_stats()
            if not st.active:
                # Step I.A: the first modelled point opens a run, weighed by
                # the prior predictive and the model prior.
                lp0 = model.log_predictive(p_n, p_gram, p_moment, p_yy, z, y)
                st.log_joint = lp0 + log_q[i]
                st.n, st.gram, st.moment, st.yy = model.add_point(
                    p_n, p_gram, p_moment, p_yy, z, y
                )
                st.active = True
                continue
            # Step I.B.1: growth (5a) and change point (5b) probabilities.
            n = np.concatenate([p_n, st.n])
            gram = np.concatenate([p_gram, st.gram])
            moment = np.concatenate([p_moment, st.moment])
            yy = np.concatenate([p_yy, st.yy])
            lp = model.log_predictive(n, gram, moment, yy, z, y)
            growth = lp[1:] + st.log_joint + log_model_post[slices[i]] + self.log_1mh
            cp = lp[0] + log_q[i] + self.log_h + log_evidence
            st.log_joint = np.concatenate([[cp], growth])
            st.n, st.gram, st.moment, st.yy = model.add_point(n, gram, moment, yy, z, y)
            # Step I.B.2: keep the most probable model-specific run lengths.
            if st.n.shape[0] > self.max_runs:
                keep = np.sort(
                    np.argpartition(-st.log_joint, self.max_runs - 1)[: self.max_runs]
                )
                st.n = st.n[keep]
                st.gram = st.gram[keep]
                st.moment = st.moment[keep]
                st.yy = st.yy[keep]
                st.log_joint = st.log_joint[keep]

        self.history = np.concatenate([self.history, y[None, :]])[-self.max_lag :]
        if t < self.min_lag:
            self._append_map(0.0)
            self.best = None
            return
        # MAP recursion (9): MAP_t = max_{r, m} p(r_t = r, m_t = m | y_1:t)
        # MAP_{t-r-1}, with n = r + 1 points in the last segment. As in the
        # official code, the joint probability of eq. (9) is normalised by the
        # evidence p(y_1:t) (eq. 6b).
        _, vals, _ = self._active_runs()
        log_evidence = logsumexp(vals)
        best, best_val = None, -np.inf
        for st in self.states:
            if not st.active:
                continue
            starts = t - st.n.astype(np.int64) + 1
            cand = st.log_joint - log_evidence + self._log_map[starts]
            j = int(np.argmax(cand))
            if cand[j] > best_val:
                best_val = float(cand[j])
                best = (int(starts[j]), st)
        self._append_map(best_val)
        self.best = best

    def _append_map(self, value: float) -> None:
        if self._n_map == self._log_map.shape[0]:
            self._log_map = np.concatenate([self._log_map, np.zeros(self._n_map)])
        self._log_map[self._n_map] = value
        self._n_map += 1

    def posterior_mass(self, max_start_gap: int) -> float:
        """Posterior probability of the runs that start at ``t - g`` or later."""
        runs, vals, _ = self._active_runs()
        log_ev = logsumexp(vals)
        sel = runs <= max_start_gap + 1
        if not np.any(sel):
            return 0.0
        return float(np.exp(logsumexp(vals[sel]) - log_ev))

    def run_length_posterior(self) -> tuple[np.ndarray, np.ndarray]:
        """Run lengths ``r = n - 1`` and their posterior probabilities."""
        runs, vals, _ = self._active_runs()
        uniq, inv = np.unique(runs, return_inverse=True)
        mass = np.full(uniq.shape[0], -np.inf)
        np.logaddexp.at(mass, inv, vals)
        return uniq.astype(np.int64) - 1, np.exp(mass - logsumexp(vals))

    def model_posterior(self) -> np.ndarray:
        """Posterior probability of the model of the current segment (6c)."""
        logs = np.array(
            [logsumexp(st.log_joint) if st.active else -np.inf for st in self.states]
        )
        return np.exp(logs - logsumexp(logs))
