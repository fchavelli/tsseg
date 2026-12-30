mSSA-CPD
========

mSSA-CPD (multivariate singular spectrum analysis change point detection) –
online detection of a change in the linear dynamics of a multivariate
series, with a CUSUM of the distance of the last lagged vectors to a
subspace estimated from past data.

Description
-----------

Multivariate singular spectrum analysis models each channel as a mix of a
few shared time series (harmonics, low-degree polynomials, exponentials and
their products), whose lagged vectors span a low-dimensional subspace of
:math:`\mathbb{R}^L`. The detector stacks the Page matrices of the first
:math:`T_0` points of every channel (non-overlapping lagged vectors of
length :math:`L`, one :math:`L \times T_0/L` matrix per channel,
concatenated) into the *base matrix*, and takes as pre-change subspace the
span of its :math:`k` leading left singular vectors. With
:math:`\hat U_\perp` an orthonormal basis of the complement and
:math:`X(t-L+1:t)` the :math:`L \times N` matrix of the last :math:`L`
points, the detection score and the CUSUM statistic are

.. math::

   D(t) = \lVert \hat U_\perp^\top X(t-L+1:t) \rVert_F^2 - c,
   \qquad y(t) = \max\{y(t-1) + D(t), 0\},

with :math:`y = 0` once the base matrix is complete. A change is detected
at the first :math:`t` with :math:`y(t) \ge h`; the detector then restarts
with a new base matrix of the :math:`T_0` points from :math:`t`. Two
variants: mSSA (Algorithm 1 of the paper) keeps the base matrix of each
run; mSSA-MW (Algorithm 2, the default) re-estimates it at each point from
the :math:`T_0` points that end :math:`L` points before :math:`t`.

The order :math:`k`, the shift :math:`c` and the threshold :math:`h` are
estimated on each base matrix by the data-driven procedure of the paper
(Appendix D.1), unless given. The paper bounds the mean time to a false
alarm from below by :math:`\exp(\Omega(h))` and the mean detection delay
from above by :math:`O(h)` (Theorems 4.1 and 4.2).

See :ref:`online-detectors` for the ``update`` API and the events it returns.

| **Type:** change point detection, online
| **Mode:** non-guided
| **Scope:** univariate and multivariate (changes of the linear dynamics:
  frequency, shape, amplitude, level while the lagged window straddles the
  change)
| **Complexity:** mSSA: one singular value decomposition of the
  :math:`L \times N T_0 / L` base matrix per run (eleven with the
  data-driven parameters), then :math:`O(L (L - k) N)` per point; mSSA-MW:
  one decomposition per point; memory :math:`O((T_0 + L) N)`

Parameters
----------

.. list-table::
   :header-rows: 1
   :widths: 20 12 12 56

   * - Name
     - Type
     - Default
     - Description
   * - ``base_size``
     - int
     - ``200``
     - :math:`T_0`, points of the base matrix, rounded down to a multiple of
       the lag. The paper sets it to 0.6 times the mean distance between
       change points of each dataset, which a non-guided detector does
       not know. Changes less than about ``base_size`` points after a
       detection are not detected.
   * - ``lag``
     - int or None
     - ``None``
     - :math:`L`, length of the lagged vectors; ``None`` uses
       :math:`\lfloor\sqrt{T_0}\rfloor`, the default of the paper's
       experiments. Section 3.3 recommends
       :math:`\lfloor\sqrt{\min(N, T_0) T_0}\rfloor` for :math:`N`
       channels.
   * - ``rank``
     - int or None
     - ``None``
     - :math:`k`, dimension of the subspace, below ``lag``; ``None``
       estimates it on each base matrix (energy rule).
   * - ``energy``
     - float
     - ``0.95``
     - Fraction of the squared Frobenius norm of the base matrix that the
       :math:`k` leading singular values must hold (rule (57) of the paper).
   * - ``shift``
     - float or None
     - ``None``
     - :math:`c \ge 0`; ``None`` estimates it on each base matrix.
   * - ``threshold``
     - float or None
     - ``None``
     - :math:`h > 0`; ``None`` uses ``threshold_factor`` times the
       cross-validated distance.
   * - ``threshold_factor``
     - float
     - ``10.0``
     - :math:`\kappa_h` of the data-driven threshold (the paper uses 5 and
       also considers 1 and 10).
   * - ``moving_window``
     - bool
     - ``True``
     - mSSA-MW (Algorithm 2) if True, mSSA (Algorithm 1) if False.
   * - ``normalize``
     - bool
     - ``True``
     - Standardise each channel on the base matrix that gives the parameters
       (not described by the paper).
   * - ``axis``
     - int
     - ``0``
     - Time axis of the input.

The attributes ``statistic_`` (CUSUM statistic at the last point),
``rank_``, ``shift_`` and ``threshold_`` (values of the current run,
``None`` while its base matrix is collected) are set once the stream has
started.

Usage
-----

.. code-block:: python

   import numpy as np
   from tsseg.algorithms import MSSADetector

   rng = np.random.default_rng(0)
   t = np.arange(2000)
   X = np.where(t < 1000, np.sin(t / 10), np.sin(t / 3))  # frequency change
   X = X + 0.05 * rng.standard_normal(2000)

   det = MSSADetector()
   for start in range(0, X.size, 100):          # a stream, 100 points at a time
       for event in det.update(X[start : start + 100]):
           print(event["position"], event["detection_time"], event["score"])

   MSSADetector(moving_window=False).fit_predict(X)  # mSSA, replay of the stream

By default, each channel is standardised with its mean and standard deviation
on the base matrix that gives the parameters, so the units of the channels do
not matter. The paper does not normalise the series: with ``normalize=False``,
channels on larger scales weigh more in the distance. A change of level alone leaves the subspace of a locally constant
series unchanged, so it shows only while the lagged window straddles it.

Implementation notes
--------------------

- Reimplemented from the paper and its supplementary material. The authors'
  repository (https://github.com/ArwaAlanqary/mSSA_cpd) has no licence: its code
  was neither read nor reused. Tests compare the
  statistic, at every point, with a direct implementation of Algorithms 1
  and 2 using TSSEG's calibration and restart choices, and check the
  data-driven values against the interpretation of Appendix D.1 below.
- The position and the detection time of an event are both the stopping
  time :math:`\hat\tau`, the paper's estimate (its F1 scores compare it with
  the labelled changes); the event score is :math:`y(\hat\tau)`.
- Several changes: the paper restarts with the base matrix
  :math:`X(\hat\tau : \hat\tau + T_0 - 1)` (Section 3.2); Algorithms 1 and 2
  stop at the first detection. Both variants restart that way.
- Data-driven parameters (Appendix D.1), for each run: :math:`k` by rule
  (57); :math:`\hat\sigma^2`, the mean square of the entries of the part of
  the base matrix beyond its :math:`k` leading singular vectors;
  :math:`a_{\max}`, the largest distance of a held-out lagged matrix to the
  subspace fitted on the others, by 10-fold cross-validation over the
  column positions (contiguous folds in time). Then :math:`c` is the next
  float above :math:`N (L - k) \hat\sigma^2 + a_{\max}` (the paper says
  "slightly larger") and :math:`h = \kappa_h a_{\max}`. Appendix D.1
  describes a single 90 % / 10 % split; the 10 folds take the maximum over
  every position of the base (a single split of the last 10 % gave lower F1
  scores on the paper's synthetic datasets). The noise estimate and the
  re-estimation at each restart are not specified by the paper; they are
  this detector's choices. In mSSA-MW they are also estimated again on the
  moving base every ``base_size`` points, and the statistic restarts from 0
  (another choice of this detector: the paper keeps them, and one outlier in
  the first base then silences the whole run). Algorithm 2 as published is
  obtained with ``normalize=False`` and given ``rank``, ``shift`` and
  ``threshold``. The estimated order is capped at
  ``lag - 1`` (rule (57) has none), so that the complement is not empty.
- Not implemented: the heuristic of Section 3.3 that grows :math:`T_0`
  until the effective rank of the base matrix stops changing
  (``base_size`` is fixed), the grid search of the paper's "best"
  results, and the lag factors 0.7 and 0.3 of Appendix D.1 (pass ``lag``).
- Reproduction (``tests/reproduction/test_mssa_synthetic.py``), on the
  univariate synthetic datasets of the paper re-created from Appendix D.3
  (20 series each) with the defaults of Appendix D.1 (``threshold_factor=5``,
  ``normalize=False``): mean F1 (margin 10) of mSSA / mSSA-MW, Mean 0.624 /
  0.657 (paper 0.673 / 0.697), Energy 0.599 / 0.566 (0.786 / 0.763), Frequency
  0.806 / 0.805 (0.874 / 0.930). With the parameters of the first base kept for
  the whole run, mSSA-MW gives 0.624, 0.597 and 0.812. With the defaults of
  tsseg and ``base_size=600``, it gives 0.647, 0.525 and 0.819.
  The gap comes mostly from missed changes: on the re-created series, rule
  (57) keeps one dimension, which leaves the slope of the slow harmonics in
  the complement and raises the data-driven threshold; with the paper's
  alternative ``rank=3``, Energy reaches 0.744 / 0.737.

- On the series published in the authors' repository, with the same defaults
  and ``base_size`` of 0.6 times the spacing (measured with the parameters kept
  for the whole run), the mean F1 of mSSA / mSSA-MW is
  also below the paper's: Mean 0.443 / 0.456, Energy 0.560 / 0.536, Frequency
  0.611 / 0.657, Mixed 0.593 / 0.543 (paper 0.740 / 0.856). The result files
  of the authors carry the option ``normalize: true``, which the paper does
  not describe. Standardising each channel on the base matrix of each run
  (``normalize=True``) raises Mixed to 0.622 / 0.750 and changes the
  univariate datasets by 0.04 at most: it explains a part of the gap only.

.. _mssa-mixed-evidence:

Multivariate Mixed recreation
-----------------------------

The same test module recreates five 1,000-sample, 100-channel series from
Appendix D.3 with seeds 0–4. It uses the linear trend as written, holds the
channel mixtures fixed within each series and redraws the harmonic parameters
at four equally spaced changes. The experiment sets ``base_size=120`` from
the known spacing, uses ``threshold_factor=5`` and ``normalize=False``, follows
TSSEG's data-driven calibration and scores alarm times with the paper's 10-sample matching margin and initial true positive.

The mean F1 is **0.361** for mSSA and **0.417** for mSSA-MW. Table 3 reports
0.740 and 0.856 for the paper's runs. The fixed base matches three of 20
labeled changes and emits 11 unmatched alarms. The moving base matches two and
emits no other alarm. In paired controls with the first segment's harmonic parameters held
throughout, mSSA raises alarms in all five series and mSSA-MW raises none.
These values describe the seeded recreation with its fixed horizon and
noise variance of 49. The realized input series and calibration split of
the published scores remain open questions.

The numerical check builds the subspace using a QR factorization of the
transposed Page matrix and an SVD of the resulting triangular matrix. It
computes the projection residual and CUSUM independently and agrees with
TSSEG's parameters, statistic, alarm times and scores on the recreated
series and their controls, including the paper's alternative ``rank=3``.
Run the check from the repository root with the following command.

.. code-block:: console

   python -m pytest -m reproduction -s tests/reproduction/test_mssa_synthetic.py -k mixed

References
----------

Alanqary, A., Alomar, A. and Shah, D. (2021). Change point detection via
multivariate singular spectrum analysis. *Advances in Neural Information
Processing Systems 34*, 23218–23230.
https://proceedings.neurips.cc/paper/2021/hash/c348616cd8a86ee661c7c98800678fad-Abstract.html

Agarwal, A., Alomar, A. and Shah, D. (2020). On multivariate singular
spectrum analysis and its variants. arXiv:2006.13448.

API reference
-------------

.. autoclass:: tsseg.algorithms.MSSADetector
   :members:
   :show-inheritance:
