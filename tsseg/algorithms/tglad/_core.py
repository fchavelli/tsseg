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


#: Matrix entries trained together: about 300 MB of activations at most, and
#: small enough to stay fast.
_MAX_ENTRIES = 2**18


class _MLP(nn.Module):
    """Networks with three tanh units per hidden layer and a sigmoid output.

    Holds ``n_models`` independent networks with the same initial weights,
    evaluated together on inputs of shape (n_models, n_points, n_inputs).
    """

    def __init__(
        self, n_inputs: int, n_layers: int, n_models: int, generator: torch.Generator
    ) -> None:
        super().__init__()
        widths = [n_inputs] + [3] * (n_layers - 1) + [1]
        self.weights = nn.ParameterList()
        self.biases = nn.ParameterList()
        for n_in, n_out in zip(widths[:-1], widths[1:], strict=True):
            # Xavier uniform; nn.init takes no generator before PyTorch 2.2
            bound = math.sqrt(6 / (n_in + n_out))
            weight = torch.empty(n_out, n_in, dtype=torch.float64)
            weight.uniform_(-bound, bound, generator=generator)
            self.weights.append(nn.Parameter(weight.mT.repeat(n_models, 1, 1)))
            self.biases.append(
                nn.Parameter(torch.zeros(n_models, 1, n_out, dtype=torch.float64))
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        last = len(self.weights) - 1
        for i, (weight, bias) in enumerate(zip(self.weights, self.biases, strict=True)):
            x = torch.baddbmm(bias, x, weight)
            x = torch.sigmoid(x) if i == last else torch.tanh(x)
        return x


class _GLAD(nn.Module):
    """GLAD (Algorithm 1): alternating minimisation unrolled ``n_iterations`` times.

    The sparsity threshold of each entry and the penalty of each iteration are
    the outputs of two small networks, shared by the matrices of the batch.
    ``n_models`` independent models, one per batch, are trained side by side.
    """

    def __init__(
        self, n_iterations: int, generator: torch.Generator, n_models: int = 1
    ) -> None:
        super().__init__()
        self.n_iterations = n_iterations
        self.n_models = n_models
        self.rho = _MLP(3, 4, n_models, generator)
        self.penalty = _MLP(2, 2, n_models, generator)
        # Offset t of the initial estimate, t = 1; its logarithm keeps t > 0.
        self.log_offset = nn.Parameter(torch.zeros(n_models, dtype=torch.float64))

    def forward(self, S: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the precision matrices of ``S`` (b, d, d) and their log det.

        The ``n_models`` batches, of the same size, follow each other in ``S``.
        """
        n, d, _ = S.shape
        models = self.n_models
        identity = torch.eye(d, dtype=S.dtype)
        offset = self.log_offset.exp().repeat_interleave(n // models)
        theta = torch.linalg.inv(S + offset[:, None, None] * identity)
        Z = theta
        lam = torch.ones(n, dtype=S.dtype)
        for _ in range(self.n_iterations):
            gap = ((Z - theta) ** 2).sum((-2, -1))
            inputs = torch.stack([gap, lam], -1).reshape(models, -1, 2)
            lam = self.penalty(inputs).reshape(n)
            Y = S / lam[:, None, None] - Z
            theta, log_det = _ThetaUpdate.apply((Y + Y.mT) / 2, 4 / lam)
            inputs = torch.stack([theta, S, Z], -1).reshape(models, -1, 3)
            rho = self.rho(inputs).reshape(n, d, d)
            Z = torch.sign(theta) * torch.relu(theta.abs() - rho)
        return theta, log_det


def recover_precisions(
    S: np.ndarray,
    *,
    epochs: int,
    learning_rate: float,
    n_iterations: int,
    seed: int,
    batch_size: int | None = None,
    verbose: bool = False,
) -> np.ndarray:
    r"""Precision matrices of successive batches of covariance matrices.

    Trains one GLAD model per batch, without labels, to minimise the mean over
    the batch of :math:`-\log\det\Theta + \langle S, \Theta \rangle`. The models
    are independent and start from the same weights; they are trained side by
    side only for speed.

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
    batch_size : int, optional
        Number of successive matrices that share one model; the last batch may
        be smaller. ``None`` trains one model on all of them.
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
    S_ = torch.from_numpy(np.asarray(S, dtype=np.float64))
    n, d, _ = S_.shape
    size = n if batch_size is None else min(batch_size, n)
    together = max(1, _MAX_ENTRIES // (size * d * d)) * size
    full = n - n % size
    # groups of whole batches, then the smaller last batch
    groups = [S_[i : min(i + together, full)] for i in range(0, full, together)]
    if full < n:
        groups.append(S_[full:])
    return np.concatenate(
        [
            _train(
                group,
                max(1, len(group) // size),
                epochs=epochs,
                learning_rate=learning_rate,
                n_iterations=n_iterations,
                seed=seed,
                verbose=verbose,
            )
            for group in groups
        ]
    )


def _train(
    S: torch.Tensor,
    n_models: int,
    *,
    epochs: int,
    learning_rate: float,
    n_iterations: int,
    seed: int,
    verbose: bool,
) -> np.ndarray:
    """Train ``n_models`` models, each on its share of ``S``, side by side."""
    started = time.perf_counter()
    model = _GLAD(n_iterations, torch.Generator().manual_seed(seed), n_models)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    every = max(1, epochs // 10)
    try:
        for epoch in range(epochs):
            optimizer.zero_grad()
            theta, log_det = model(S)
            # the sum over the models of the mean loss of each
            loss = ((S * theta).sum((-2, -1)) - log_det).mean() * n_models
            loss.backward()
            optimizer.step()
            if verbose and epoch % every == 0:
                print(f"GLAD epoch {epoch}/{epochs}: loss {loss.item() / n_models:.6g}")
        with torch.no_grad():
            theta, _ = model(S)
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
            f"GLAD trained on {len(S)} windows in {time.perf_counter() - started:.1f} s"
        )
    return theta.numpy()
