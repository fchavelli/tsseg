# SPDX-License-Identifier: AGPL-3.0-only
r"""Sparse graph recovery with an unrolled graphical lasso, in PyTorch.

Written from the equations of three papers: the GLAD cell (Shrivastava et al.,
ICLR 2020, eq. 6 to 8 and Algorithm 1), its unsupervised multitask loss
(uGLAD: Shrivastava et al., 2022, eq. 5 and 7) and its use on the windows of a
time series (tGLAD: Imani and Shrivastava, 2023, Section 3.2). PyTorch is
needed at import time: import this module inside the methods that use it.
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch
from torch import nn

__all__ = ["recover_precisions"]


class _ThetaUpdate(torch.autograd.Function):
    r"""Closed-form update of the precision matrix, batched.

    For a symmetric :math:`Y = U \operatorname{diag}(y) U^\top` and
    :math:`c = 4 / \lambda`, computes

    .. math:: \Theta = \tfrac12 \bigl(-Y + (Y^2 + c I)^{1/2}\bigr)
              = U \operatorname{diag}(f(y)) U^\top,
              \quad f(y) = \tfrac12 (\sqrt{y^2 + c} - y) > 0.

    The gradient of a spectral function involves the divided differences
    :math:`(f(y_i) - f(y_j)) / (y_i - y_j)`. Here they simplify to
    :math:`\tfrac12 ((y_i + y_j) / (r_i + r_j) - 1)` with
    :math:`r = \sqrt{y^2 + c}`, which stays finite for equal eigenvalues,
    where differentiating the eigendecomposition itself would not.

    Also returns :math:`\log\det \Theta`, of gradient
    :math:`-U \operatorname{diag}(1 / r) U^\top` with respect to :math:`Y`.
    """

    @staticmethod
    def forward(ctx, Y, c):
        y, U = torch.linalg.eigh(Y)
        root = torch.sqrt(y**2 + c[:, None])
        # c / (2 (r + y)) equals (r - y) / 2 without cancellation for y > 0
        f = torch.where(y > 0, c[:, None] / (2 * (root + y.abs())), (root - y) / 2)
        ctx.save_for_backward(y, U, root, f)
        return (U * f[:, None, :]) @ U.mT, f.log().sum(-1)

    @staticmethod
    def backward(ctx, grad_theta, grad_log_det):
        y, U, root, f = ctx.saved_tensors
        inner = U.mT @ grad_theta @ U
        differences = (y[:, :, None] + y[:, None, :]) / (
            root[:, :, None] + root[:, None, :]
        )
        inner_y = inner * (differences - 1) / 2
        inner_y = inner_y - torch.diag_embed(grad_log_det[:, None] / root)
        diagonal = torch.diagonal(inner, dim1=-2, dim2=-1) + grad_log_det[:, None] / f
        return U @ inner_y @ U.mT, (diagonal / (4 * root)).sum(-1)


def _mlp(n_inputs: int, n_layers: int, generator: torch.Generator) -> nn.Sequential:
    """Network with three tanh units per hidden layer and a sigmoid output."""
    widths = [n_inputs] + [3] * (n_layers - 1) + [1]
    layers: list[nn.Module] = []
    for i, (n_in, n_out) in enumerate(zip(widths[:-1], widths[1:], strict=True)):
        linear = nn.utils.skip_init(nn.Linear, n_in, n_out, dtype=torch.float64)
        # Xavier uniform; nn.init takes no generator before PyTorch 2.2
        bound = math.sqrt(6 / (n_in + n_out))
        with torch.no_grad():
            linear.weight.uniform_(-bound, bound, generator=generator)
            linear.bias.zero_()
        layers += [linear, nn.Sigmoid() if i == n_layers - 1 else nn.Tanh()]
    return nn.Sequential(*layers)


class _GLAD(nn.Module):
    """GLAD (Algorithm 1): alternating minimisation unrolled ``n_iterations`` times.

    The sparsity threshold of each entry and the penalty of each iteration are
    the outputs of two small networks, shared by the matrices of the batch.
    """

    def __init__(self, n_iterations: int, generator: torch.Generator) -> None:
        super().__init__()
        self.n_iterations = n_iterations
        self.rho = _mlp(3, 4, generator)
        self.penalty = _mlp(2, 2, generator)
        # Offset t of the initial estimate, t = 1; its logarithm keeps t > 0.
        self.log_offset = nn.Parameter(torch.zeros((), dtype=torch.float64))

    def forward(self, S: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the precision matrices of ``S`` (b, d, d) and their log det."""
        identity = torch.eye(S.shape[-1], dtype=S.dtype)
        theta = torch.linalg.inv(S + self.log_offset.exp() * identity)
        Z = theta
        lam = torch.ones(S.shape[0], dtype=S.dtype)
        for _ in range(self.n_iterations):
            gap = ((Z - theta) ** 2).sum((-2, -1))
            lam = self.penalty(torch.stack([gap, lam], -1)).squeeze(-1)
            Y = S / lam[:, None, None] - Z
            theta, log_det = _ThetaUpdate.apply((Y + Y.mT) / 2, 4 / lam)
            rho = self.rho(torch.stack([theta, S, Z], -1)).squeeze(-1)
            Z = torch.sign(theta) * torch.relu(theta.abs() - rho)
        return theta, log_det


def recover_precisions(
    S: np.ndarray,
    *,
    epochs: int,
    learning_rate: float,
    n_iterations: int,
    seed: int,
    verbose: bool = False,
) -> np.ndarray:
    r"""Precision matrices of a batch of covariance matrices.

    Trains one GLAD model on the batch, without labels, to minimise the mean
    over the batch of :math:`-\log\det\Theta + \langle S, \Theta \rangle`.

    Parameters
    ----------
    S : np.ndarray of shape (n_matrices, n_channels, n_channels)
        Symmetric positive definite matrices.
    epochs, learning_rate : int, float
        Number of Adam steps and their size.
    n_iterations : int
        Number of unrolled iterations of GLAD.
    seed : int
        Seed of the initial weights. The global generator is left untouched.
    verbose : bool, default=False
        Print the loss about ten times over the training, and the runtime.

    Returns
    -------
    np.ndarray of shape (n_matrices, n_channels, n_channels)
        Symmetric positive definite matrices.

    Raises
    ------
    FloatingPointError
        If the training diverges.
    """
    started = time.perf_counter()
    S_ = torch.from_numpy(np.asarray(S, dtype=np.float64))
    model = _GLAD(n_iterations, torch.Generator().manual_seed(seed))
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    every = max(1, epochs // 10)
    try:
        for epoch in range(epochs):
            optimizer.zero_grad()
            theta, log_det = model(S_)
            loss = ((S_ * theta).sum((-2, -1)) - log_det).mean()
            loss.backward()
            optimizer.step()
            if verbose and epoch % every == 0:
                print(f"GLAD epoch {epoch}/{epochs}: loss {loss.item():.6g}")
        with torch.no_grad():
            theta, _ = model(S_)
        failed = not torch.isfinite(theta).all()
    except torch.linalg.LinAlgError:
        # eigenvalues of a matrix that is not finite
        failed = True
    if failed:
        raise FloatingPointError(
            "the graph recovery diverged: lower learning_rate or raise eval_offset"
        )
    if verbose:
        print(
            f"GLAD trained on {len(S_)} windows in {time.perf_counter() - started:.1f} s"
        )
    return theta.numpy()
