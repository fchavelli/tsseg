NEWMA
=====

NEWMA (No-prior-knowledge Exponentially Weighted Moving Average) – model-free
online change point detection from two moving averages of random features,
in constant memory.

Description
-----------

NEWMA maps each point :math:`x_t \in \mathbb{R}^d` to random Fourier
features :math:`\Psi(x_t)` of a Gaussian kernel and keeps two exponentially
weighted moving averages of them, with a fast and a slow forgetting factor
:math:`\Lambda > \lambda`:

.. math::

   z_t = (1 - \Lambda) z_{t-1} + \Lambda \Psi(x_t), \qquad
   z'_t = (1 - \lambda) z'_{t-1} + \lambda \Psi(x_t).

Their difference compares a weighted average of the features over the last
:math:`B` points (``window_size``) with one over the older points, without
storing any point. Its norm :math:`S_t = \lVert z_t - z'_t \rVert` is,
up to a constant factor, an approximation of the maximum mean discrepancy
between recent and older points,
so it grows after a change in the distribution of the stream: mean,
variance or shape. A point is flagged when :math:`S_t` meets or exceeds its
threshold, adaptive by default: :math:`S_t^2 \ge \mu_t + a \sigma_t`, where
:math:`\mu_t` and :math:`\sigma_t` are exponentially weighted estimates of
the mean and standard deviation of :math:`S_t^2`.

The forgetting factors follow from ``window_size`` by the paper's heuristic,
the number of features from the forgetting factors, and the kernel bandwidth
from the warm-up points (median trick). An event is emitted at the first
point of each excursion above the threshold, at its detection time (NEWMA
does not estimate where a change starts), unless it comes less than
``min_distance`` points after the previous event.

See :ref:`online-detectors` for the ``update`` API and the events it returns.

| **Type:** change point detection, online
| **Mode:** non-guided
| **Scope:** univariate and multivariate (changes in distribution)
| **Complexity:** :math:`O(m d)` time and memory per point, for *m*
  random features and *d* channels, independent of the length of the
  stream, after a warm-up of ``n_warmup`` points kept in memory
| **Implementation:** reimplemented from the paper (``tsseg``)

Parameters
----------

.. list-table::
   :header-rows: 1
   :widths: 22 14 64

   * - Name
     - Default
     - Description
   * - ``window_size``
     - ``250``
     - Window size :math:`B` compared with the older points (the paper's
       synthetic experiment). Choose at most one sixth of the shortest segment
       to detect: with a longer window, the averages still hold the previous
       change
   * - ``forgetting_factor``
     - ``None``
     - Fast forgetting factor :math:`\Lambda`; ``None``: the heuristic of
       Section 3.3 of the paper (0.00811 for :math:`B = 250`). The slow one
       keeps the window size :math:`B`.
   * - ``n_features``
     - ``None``
     - Number of random features; ``None``:
       :math:`\lceil (\Lambda + \lambda)^{-2} / 4 \rceil` (2,670 for
       :math:`B = 250`)
   * - ``bandwidth``
     - ``None``
     - Gaussian kernel bandwidth; ``None``: median of the distances between
       the warm-up points
   * - ``n_warmup``
     - ``None``
     - Warm-up points, without change points; ``None``: ``2 * window_size``
   * - ``threshold``
     - ``None``
     - Fixed threshold on :math:`S_t`; ``None``: adaptive threshold
   * - ``adaptive_rate``
     - ``None``
     - Rate of the adaptive threshold estimates; ``None``: :math:`\lambda`
   * - ``threshold_coef``
     - ``1.64``
     - Coefficient :math:`a` of the adaptive threshold (the paper's
       example)
   * - ``min_distance``
     - ``None``
     - Alarms less than ``min_distance`` points after the previous one are
       dropped as repeated reports of the same change; ``None``:
       ``window_size // 2``, ``0``: none is dropped
   * - ``random_state``
     - ``None``
     - Seed of the random frequencies
   * - ``axis``
     - ``0``
     - Time axis of the input

The attributes ``statistic_`` (:math:`S_t` at the last point),
``threshold_`` (threshold on :math:`S_t` at the last point), ``bandwidth_``
and ``forgetting_factors_`` describe the stream.

Usage
-----

.. code-block:: python

   import numpy as np
   from tsseg.algorithms import NEWMADetector

   rng = np.random.default_rng(0)
   X = np.concatenate([rng.normal(0, 1, (1500, 2)), rng.normal(3, 1, (1500, 2))])

   det = NEWMADetector(window_size=100, random_state=0)
   for block in np.array_split(X, 6):
       events = det.update(block)     # events detected in this block
   change_points = NEWMADetector(window_size=100, random_state=0).predict(X)

The adaptive threshold targets 5% of the points above it if :math:`S_t^2`
were Gaussian, the paper's heuristic (it is closer to a weighted chi-square):
on univariate white noise, about 8.5% are above it, and the defaults emit
about 3 events per 1,000 points after the warm-up (``threshold_coef=3``:
about 1.4), and about 14 with ``min_distance=0``. The threshold also learns from the changes of the stream: on a re-creation of
the paper's synthetic stream, with a change every 2,000 points, it emits 0.04
false alarm per change. Raising ``threshold_coef`` increases the adaptive
cutoff. For an alarm budget, count the alarms at your warm-up length and
horizon as described in :ref:`online-threshold`. The
early points after the warm-up can produce alarms while the moving
averages and threshold estimates settle.

Implementation notes
--------------------

- Reimplemented from the paper only: the authors' code has no licence.
- Random Fourier features :math:`m^{-1/2} (e^{i \omega_j^\top x})_j`, with
  :math:`\omega_j \sim \mathcal{N}(0, \sigma^{-2} I_d)`, computed as their
  cosines and sines (same norm). Channels are not rescaled.
- Warm-up (tsseg's choice; the paper gives no detail): the first
  ``n_warmup`` points give the bandwidth and the common start
  :math:`z_0 = z'_0` (their mean feature); they are then fed to the
  averages and the threshold, without reporting changes. ``2 * window_size``
  is the time from which the paper considers NEWMA applicable.
- Adaptive threshold estimates start from 0, as in the paper; their rate
  :math:`\alpha`, which the paper does not give, defaults to
  :math:`\lambda`.
- The paper flags every point at or above the threshold; here a point is
  flagged strictly above the adaptive threshold, and an event is emitted where
  the flags start. On a constant start, the statistic and the threshold are
  both 0, and a flag there would hide the first change. A statistic close to the threshold crosses it many
  times, hence ``min_distance`` (tsseg's choice).
- The heuristic of Section 3.3, as written, gives
  :math:`\Lambda^\star = 0.00811` for :math:`B = 250`; the paper's Figure 10
  reports 0.00606 (and :math:`m = 3457`) for the same window.
- Not implemented: Fastfood and optical random features, other embeddings,
  the thresholds of Sections 5.1 and 5.2 (average run length, asymptotic
  distribution).
- Reproduction (``tests/reproduction/test_newma_synthetic.py``), on the
  paper's synthetic Gaussian mixture stream (Section 6.2, 50 changes, its
  unstated parameters chosen): defaults 0.04 false alarm per change, delay
  81 points, no missed change; values of Figure 10: 0.04, 54, none. The
  paper's Figure 11(a) shows about 1.9, 90 and 0.4% for NEWMA-RFF.

References
----------

Keriven, N., Garreau, D. and Poli, I. (2020). NEWMA: a new method for
scalable model-free online change-point detection. *IEEE Transactions on
Signal Processing*, 68, 3515–3528. https://arxiv.org/abs/1805.08061

API reference
-------------

.. autoclass:: tsseg.algorithms.NEWMADetector
   :members:
   :show-inheritance:
