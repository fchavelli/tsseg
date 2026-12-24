# SPDX-License-Identifier: AGPL-3.0-only AND BSD-3-Clause
"""KL-CPD networks, MMD estimate and training loop.

Port to current PyTorch of the official KL-CPD code (``klcpd.py``,
``mmd_util.py``, ``optim.py``, ``data_loader.py`` of
https://github.com/OctoberChang/klcpd_code, commit ``b3a32ee``, written for
Python 2.7 and PyTorch 0.2).

Copyright (c) 2019, author of KLCPD paper. All rights reserved.
Distributed under the BSD 3-Clause License (see ``LICENSE`` in this folder).
"""

from __future__ import annotations

import copy
import math

import numpy as np
import torch
from torch import nn

__all__ = [
    "NetD",
    "NetG",
    "batch_mmd2",
    "batch_mmd2_rff",
    "median_heuristic",
    "score_windows",
    "train_klcpd",
    "window_pairs",
]

N_BASIS = 1024
"""Random Fourier features per kernel bandwidth (``mmd_util.py``)."""


class NetG(nn.Module):
    """Generator: GRU encoder of the past window, noisy GRU decoder.

    The decoder reads the future window shifted right by one step (teacher
    forcing) from the encoder's last hidden state plus Gaussian noise, and a
    linear layer maps its states back to the data space.
    """

    def __init__(self, var_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.rnn_enc_layer = nn.GRU(var_dim, hidden_dim, num_layers=1, batch_first=True)
        self.rnn_dec_layer = nn.GRU(var_dim, hidden_dim, num_layers=1, batch_first=True)
        self.fc_layer = nn.Linear(hidden_dim, var_dim)

    def forward(
        self, X_p: torch.Tensor, X_f: torch.Tensor, noise: torch.Tensor
    ) -> torch.Tensor:
        _, h_t = self.rnn_enc_layer(X_p)
        Y_f, _ = self.rnn_dec_layer(_shift_right_one(X_f), h_t + noise)
        return self.fc_layer(Y_f)


class NetD(nn.Module):
    """Deep kernel: GRU encoder ``f_phi`` and GRU decoder ``F_psi``.

    The encoder's hidden states are the samples compared by the MMD; the
    decoder reconstructs the input from them (auto-encoder regulariser).
    """

    def __init__(self, var_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.rnn_enc_layer = nn.GRU(var_dim, hidden_dim, batch_first=True)
        self.rnn_dec_layer = nn.GRU(hidden_dim, var_dim, batch_first=True)

    def forward(self, X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        X_enc, _ = self.rnn_enc_layer(X)
        X_dec, _ = self.rnn_dec_layer(X_enc)
        return X_enc, X_dec


def _shift_right_one(X: torch.Tensor) -> torch.Tensor:
    """``{x_t, ..., x_{t+w-1}} -> {0, x_t, ..., x_{t+w-2}}`` along time."""
    return torch.cat((torch.zeros_like(X[:, :1, :]), X[:, :-1, :]), dim=1)


def median_heuristic(
    X: np.ndarray, beta: float = 0.5, max_n: int = 3000
) -> list[float]:
    """Kernel bandwidths from the median squared distance between points.

    Returns ``med * [beta**2, beta, 1, 1 / beta, 1 / beta**2]`` where ``med``
    is the median of the squared Euclidean distances between distinct rows of
    ``X`` (``mmd_util.median_heuristic``). The official code uses the first
    30,000 rows (a dense 30,000 x 30,000 matrix); a series longer than
    ``max_n`` points is subsampled here at ``max_n`` evenly spaced rows. A
    zero median (more than half the pairs equal) is replaced by 1.
    """
    X = np.asarray(X, dtype=float)
    if X.shape[0] > max_n:
        X = X[np.linspace(0, X.shape[0] - 1, max_n).round().astype(int)]
    sq = np.sum(X**2, axis=1)
    D2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * X @ X.T, 0.0)
    med = float(np.median(D2[np.triu_indices_from(D2, k=1)])) if len(X) > 1 else 0.0
    if not med > 0:
        med = 1.0
    return [med * b for b in (beta**2, beta, 1.0, 1.0 / beta, 1.0 / beta**2)]


def batch_mmd2(
    X_p_enc: torch.Tensor, X_f_enc: torch.Tensor, sigma_var: torch.Tensor
) -> torch.Tensor:
    r"""Squared MMD between paired sets of vectors, computed exactly.

    ``X_p_enc[i]`` and ``X_f_enc[i]`` (shape ``(seq_len, nz)``) are two
    samples, compared with the kernel :math:`k(x, y) = \sum_s \exp(-\|x -
    y\|^2 / (2 \sigma_s^2))`, :math:`\sigma_s` in ``sigma_var``. Returns
    the biased (V-statistic) estimate per pair, shape ``(batch_size,)``: the
    expectation of :func:`batch_mmd2_rff`, the official code's random-feature
    estimate, without its sampling noise and about a hundred times faster.
    """

    def kernel_mean(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        sq = (
            (A**2).sum(-1).unsqueeze(2)
            + (B**2).sum(-1).unsqueeze(1)
            - 2.0 * torch.bmm(A, B.transpose(1, 2))
        ).clamp_min(0.0)
        gamma = 1.0 / (2.0 * sigma_var**2)
        return torch.exp(-sq.unsqueeze(-1) * gamma).sum(-1).mean((1, 2))

    return (
        kernel_mean(X_p_enc, X_p_enc)
        + kernel_mean(X_f_enc, X_f_enc)
        - 2.0 * kernel_mean(X_p_enc, X_f_enc)
    )


def batch_mmd2_rff(
    X_p_enc: torch.Tensor, X_f_enc: torch.Tensor, sigma_var: torch.Tensor
) -> torch.Tensor:
    """Squared MMD between paired sets of vectors, by random Fourier features.

    The official code's estimate (``mmd_util.batch_mmd2_loss``), kept as the
    reference of :func:`batch_mmd2`.

    ``X_p_enc[i]`` and ``X_f_enc[i]`` (shape ``(seq_len, nz)``) are two
    samples; the kernel is the sum of the Gaussian kernels whose bandwidths
    are ``sigma_var``. Each of the ``N_BASIS * len(sigma_var)`` random
    frequencies is drawn from :math:`\\mathcal N(0, I) / \\sigma` with
    :math:`\\sigma` uniform among ``sigma_var``: the official code draws this
    choice with ``softmax(1e6 * U)``, ``U`` uniform, i.e. a one-hot argmax.
    Note that ``sigma_var`` divides the frequencies directly, so it acts as a
    bandwidth although the median heuristic returns squared distances (as in
    the official code). Returns the biased estimate per pair, shape
    ``(batch_size,)``.
    """
    batch_size, _, nz = X_p_enc.shape
    n_mixtures = sigma_var.shape[0]
    n_samples = N_BASIS * n_mixtures
    W = torch.randn(batch_size * n_samples, nz, dtype=X_p_enc.dtype)
    choice = torch.randint(n_mixtures, (batch_size * n_samples,))
    W = W / sigma_var[choice].unsqueeze(1)
    W = W.view(batch_size, n_samples, nz).transpose(1, 2)
    XW_p = torch.bmm(X_p_enc, W)
    XW_f = torch.bmm(X_f_enc, W)
    cnst = math.sqrt(1.0 / N_BASIS)
    z_p = cnst * torch.cat((torch.cos(XW_p), torch.sin(XW_p)), 2)
    z_f = cnst * torch.cat((torch.cos(XW_f), torch.sin(XW_f)), 2)
    return torch.sum((z_p.mean(1) - z_f.mean(1)) ** 2, 1)


def window_pairs(
    Z: np.ndarray, times: np.ndarray, past: int, future: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Past windows ``Z[t - past:t]`` and future windows ``Z[t:t + future]``."""
    Z = np.asarray(Z, dtype=np.float32)
    times = np.asarray(times, dtype=np.int64)[:, None]
    X_p = Z[times + np.arange(-past, 0)]
    X_f = Z[times + np.arange(future)]
    return torch.from_numpy(X_p), torch.from_numpy(X_f)


def _minibatch_stream(n: int, batch_size: int):
    """Minibatch indices of successive passes, each over a new permutation."""
    while True:
        perm = torch.randperm(n)
        for s in range(0, n, batch_size):
            yield perm[s : s + batch_size]


def _clip_grad(params: list[torch.Tensor], max_norm: float) -> None:
    """Rescale the gradients to a total norm of ``max_norm`` (``optim.py``)."""
    total = math.sqrt(sum(float(p.grad.norm(2)) ** 2 for p in params))
    coef = max_norm / (total + 1e-6)
    if coef < 1:
        for p in params:
            p.grad.mul_(coef)


def train_klcpd(
    X_p_all: torch.Tensor,
    X_f_all: torch.Tensor,
    sigma_var: torch.Tensor,
    *,
    hidden_dim: int = 10,
    lambda_ae: float = 1e-3,
    lambda_real: float = 1.0,
    weight_clip: float = 0.1,
    critic_iters: int = 5,
    max_epochs: int = 2000,
    batch_size: int = 64,
    lr: float = 3e-4,
    weight_decay: float = 0.0,
    grad_clip: float = 10.0,
    eval_freq: int = 25,
    stop_mmd: float = 1e-5,
) -> NetD:
    """Train the generator and the deep kernel (``klcpd.py`` main loop).

    Minibatches of the shuffled window pairs (reshuffled at every pass)
    alternate ``critic_iters`` updates of the kernel ``NetD`` (gradient ascent on
    ``MMD2(X_f, Y_f) - lambda_ae * (reconstruction errors) - lambda_real *
    MMD2(X_p, X_f)``, encoder weights clipped to ``[-weight_clip,
    weight_clip]`` before each update) with one update of the generator
    ``NetG`` (descent on ``MMD2(X_f, Y_f)``), each update on a new minibatch.
    Every ``eval_freq`` generator updates, the kernel is kept if the last
    minibatch's ``MMD2(X_p, X_f)`` is the lowest seen at such a check (the
    official code saves its test predictions there). Training stops after
    ``max_epochs`` passes (``max_epochs * ceil(n / batch_size)`` minibatches),
    or as soon as that ``MMD2(X_p, X_f)`` falls below
    ``stop_mmd`` (the paper's Algorithm 1 stops on ``MMD2(X_f, Y_f)``).
    Returns the kept kernel, or the last one if no check
    happened. Uses torch's global random generator.

    As in the official code, the alternation restarts at every pass, and the
    generator update is dropped when the pass has no minibatch left for it.
    A pass of at most ``critic_iters`` minibatches would then never update
    the generator: for such short series, and only for them, the alternation
    runs across passes instead.
    """
    var_dim = X_p_all.shape[2]
    netG = NetG(var_dim, hidden_dim)
    netD = NetD(var_dim, hidden_dim)
    params_G = list(netG.parameters())
    params_D = list(netD.parameters())
    opt_G = torch.optim.Adam(params_G, lr=lr, weight_decay=weight_decay)
    opt_D = torch.optim.Adam(params_D, lr=lr, weight_decay=weight_decay)

    n = X_p_all.shape[0]
    n_batches = math.ceil(n / batch_size)
    gen_iterations = 0
    best_mmd_real = math.inf
    best_state = None
    batches = _minibatch_stream(n, batch_size)
    # A block ends the alternation: one pass (official code), or all the
    # passes when a pass is too short to reach a generator update.
    if n_batches > critic_iters:
        n_blocks, block_len = max_epochs, n_batches
    else:
        n_blocks, block_len = 1, max_epochs * n_batches
    stopped = False
    for _ in range(n_blocks):
        used = 0
        while used < block_len:
            # (1) Update the kernel (NetD)
            for p in params_D:
                p.requires_grad_(True)
            for _ in range(critic_iters):
                with torch.no_grad():
                    for p in netD.rnn_enc_layer.parameters():
                        p.clamp_(-weight_clip, weight_clip)
                if used == block_len:
                    break
                idx = next(batches)
                used += 1
                X_p, X_f = X_p_all[idx], X_f_all[idx]
                X_p_enc, _ = netD(X_p)
                X_f_enc, X_f_dec = netD(X_f)
                with torch.no_grad():
                    noise = torch.randn(1, len(idx), hidden_dim)
                    Y_f = netG(X_p, X_f, noise)
                Y_f_enc, Y_f_dec = netD(Y_f)
                D_mmd2 = batch_mmd2(X_f_enc, Y_f_enc, sigma_var)
                mmd2_real = batch_mmd2(X_p_enc, X_f_enc, sigma_var)
                real_L2_loss = torch.mean((X_f - X_f_dec) ** 2)
                fake_L2_loss = torch.mean((Y_f - Y_f_dec) ** 2)
                lossD = (
                    D_mmd2.mean()
                    - lambda_ae * (real_L2_loss + fake_L2_loss)
                    - lambda_real * mmd2_real.mean()
                )
                opt_D.zero_grad()
                (-lossD).backward()  # ``lossD.backward(mone)``: ascent
                _clip_grad(params_D, grad_clip)
                opt_D.step()

            # (2) Update the generator (NetG)
            for p in params_D:
                p.requires_grad_(False)
            if used == block_len:
                break  # end of the block: no generator update
            idx = next(batches)
            used += 1
            X_p, X_f = X_p_all[idx], X_f_all[idx]
            X_f_enc, _ = netD(X_f)
            noise = torch.randn(1, len(idx), hidden_dim)
            Y_f = netG(X_p, X_f, noise)
            Y_f_enc, _ = netD(Y_f)
            G_mmd2 = batch_mmd2(X_f_enc, Y_f_enc, sigma_var)
            opt_G.zero_grad()
            G_mmd2.mean().backward()
            _clip_grad(params_G, grad_clip)
            opt_G.step()
            gen_iterations += 1

            last_mmd_real = float(mmd2_real.mean())
            if gen_iterations % eval_freq == 0 and last_mmd_real < best_mmd_real:
                best_mmd_real = last_mmd_real
                best_state = copy.deepcopy(netD.state_dict())
            if last_mmd_real < stop_mmd:
                stopped = True  # the official code exits here
                break
        if stopped:
            break

    if best_state is not None:
        netD.load_state_dict(best_state)
    for p in params_D:
        p.requires_grad_(False)
    netD.eval()
    return netD


@torch.no_grad()
def score_windows(
    netD: NetD,
    X_p_all: torch.Tensor,
    X_f_all: torch.Tensor,
    sigma_var: torch.Tensor,
    batch_size: int = 64,
) -> np.ndarray:
    """``MMD2(f(X_p), f(X_f))`` for every window pair (``valid_epoch``)."""
    out = []
    for s in range(0, X_p_all.shape[0], batch_size):
        X_p_enc, _ = netD(X_p_all[s : s + batch_size])
        X_f_enc, _ = netD(X_f_all[s : s + batch_size])
        out.append(batch_mmd2(X_p_enc, X_f_enc, sigma_var))
    return torch.cat(out).numpy().astype(float)
