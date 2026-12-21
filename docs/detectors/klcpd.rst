KL-CPD
======

Kernel change-point detection with an auxiliary deep generative model.

Description
-----------

At every time :math:`t`, the past window :math:`X^{(l)} = \{x_{t-w}, \dots,
x_{t-1}\}` and the future window :math:`X^{(r)} = \{x_t, \dots,
x_{t+w-1}\}` (``window_size``) are compared by the squared maximum mean
discrepancy (MMD) of their encodings by a GRU :math:`f_\phi`, with a sum of
Gaussian kernels whose bandwidths follow the median heuristic. The higher the
MMD, the more likely a change at :math:`t`.

The encoder is a deep kernel learned on the series itself, without labels.
With few samples after a change, the paper replaces the unknown post-change
distribution by a surrogate :math:`G_\theta`: a GRU generator
:math:`g_\theta` that encodes the past window and decodes a noisy version of
the future window. The kernel maximises a lower bound of the power of the
two-sample test (eq. 8 of the paper),

.. math::

   \min_\theta \max_\phi \; M_{f_\phi}(P, G_\theta)
   - \lambda \, \hat M_{f_\phi}(X^{(l)}, X^{(r)})
   - \beta \, \mathbb E_{\nu \in P \cup G_\theta}
     \| \nu - F_\psi(f_\phi(\nu)) \|_2^2,

where the second term controls the type-I error on consecutive real windows
(``lambda_real``) and the third is the reconstruction error of a GRU decoder
:math:`F_\psi` (``lambda_ae``), which keeps :math:`f_\phi` close to
injective. Kernel and generator are trained adversarially (Algorithm 1):
``critic_iters`` updates of the kernel, with its encoder weights clipped to
``[-weight_clip, weight_clip]``, per update of the generator.

Change points are the peaks of the score at least ``min_distance`` points
apart (``window_size`` by default): the ``n_cps`` highest ones in guided
mode, otherwise those more than ``threshold`` robust standard deviations
above the median score. The paper only evaluates the score over all
thresholds (ROC curves); this rule is tsseg's. The score is kept in the
``scores_`` attribute after ``predict``.

| **Type:** change point detection
| **Supervision:** unsupervised (``threshold``) or semi-supervised (``n_cps``)
| **Scope:** univariate and multivariate
| **Complexity:** :math:`O(E \cdot T \cdot w \cdot d_h (d_h + w))` for
  :math:`E` passes (``max_epochs``) over a series of length :math:`T`; about
  40 s for 1,000 points with the defaults (two CPU threads)
| **Requires:** PyTorch (``pip install tsseg[torch]``)

Parameters
----------

.. list-table::
   :header-rows: 1
   :widths: 22 14 18 46

   * - Name
     - Type
     - Default
     - Description
   * - ``window_size``
     - int
     - ``25``
     - Length :math:`w` of the past and future windows (paper value). The
       series needs at least :math:`2w` points.
   * - ``hidden_dim``
     - int
     - ``10``
     - Hidden units :math:`d_h` of every GRU (paper value).
   * - ``lambda_real``
     - float
     - ``1.0``
     - Weight :math:`\lambda` of the MMD between consecutive real windows
       (official experiment script; the paper tunes it on labels).
   * - ``lambda_ae``
     - float
     - ``1e-3``
     - Weight :math:`\beta` of the reconstruction error (official code).
   * - ``weight_clip``
     - float
     - ``0.1``
     - Clipping bound of the encoder weights (official code).
   * - ``critic_iters``
     - int
     - ``5``
     - Kernel updates per generator update (official code).
   * - ``max_epochs``
     - int
     - ``100``
     - Passes over the window pairs (the official experiments use 2,000).
   * - ``batch_size``
     - int
     - ``64``
     - Window pairs per update (official experiment script).
   * - ``learning_rate``
     - float
     - ``3e-4``
     - Adam learning rate of both networks (official code).
   * - ``n_cps``
     - int or None
     - ``None``
     - Number of change points (guided mode).
   * - ``threshold``
     - float
     - ``5.0``
     - Unsupervised mode: minimum peak height above the median score, in
       robust standard deviations (tsseg).
   * - ``min_distance``
     - int or None
     - ``None``
     - Minimum distance between change points; ``None`` uses
       ``window_size``.
   * - ``random_state``
     - int or None
     - ``None``
     - Seed of the initialisation, minibatches, noise; ``None`` uses 0.

Usage
-----

.. code-block:: python

   from tsseg.algorithms import KLCPDDetector

   # peaks above the threshold
   cps = KLCPDDetector().fit_predict(X)

   # known number of change points
   detector = KLCPDDetector(n_cps=3)
   cps = detector.fit_predict(X)
   score = detector.scores_

**Implementation:** port to current PyTorch of the official code
(`OctoberChang/klcpd_code <https://github.com/OctoberChang/klcpd_code>`_,
BSD 3-Clause licence). The kernel MMD is computed exactly, where the code
draws 5,120 random Fourier features at every estimate (same expectation,
without its noise, about a hundred times faster on CPU). The networks are
trained on all window pairs of the series to segment, which they then score.

**Reference:** Chang, Li, Yang & Póczos (2019), *Kernel Change-point
Detection with Auxiliary Deep Generative Models*, ICLR 2019.

API reference
-------------

.. automodule:: tsseg.algorithms.klcpd.detector
   :members:
   :show-inheritance:
   :undoc-members:
