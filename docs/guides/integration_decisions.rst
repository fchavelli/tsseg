Choices made for each detector
==============================

Papers leave details open, and some published settings do not suit every use.
This page lists what tsseg decided, and what is still open. The pages of the
detectors give the details, and the :doc:`changelog <../changelog>` the
corrections. The rules for new detectors are in :doc:`integration_policy`.

Change point detectors
----------------------

.. list-table::
   :header-rows: 1
   :widths: 18 52 30

   * - Detector
     - Choice
     - Limit or open question
   * - BEAST
     - Runs once per channel, then keeps the changes that enough channels
       support, as many as the median count. Seasonal fits run in a separate
       process, because the native library can crash.
     - Changes that occur at different times in different channels can be
       missed.
   * - BOCD (offline)
     - Returns the most probable segmentation on a grid of positions.
     -
   * - Cachalot
     - Chooses among candidate positions, and takes the union of the channels.
     - The precision of the paper is not found again.
   * - ChangeFinder
     - The loss uses the variance of the model before its update, in both
       stages. The former score is still available under its own name. Channels
       are combined with the L2 norm.
     - A fixed threshold must be set again when the score changes.
   * - ChangeForest
     - With a given number of changes, takes the splits of largest gain first.
     - May return fewer changes than asked. The significance test ignores
       the dependence between points.
   * - ClaSP, CLaP
     - A split is accepted by the significance test of claspy or by a minimum
       score. Windows are z-normalised by default. Constant channels are
       ignored.
     - No rule is better on every series, and the test refuses more splits on
       longer ones. Z-normalised windows hide shifts of the mean; the
       Euclidean distance sees them, but loses on changes of shape.
   * - E-Agglo
     - Among equal values of the objective, takes the one with fewer change
       points. ``ecp`` can keep more.
     -
   * - ESPRESSO, TIRE, TS-CP2
     - Windows and distances are given in time points.
     - TIRE and TS-CP2 learn a model: their results depend on the seed.
   * - RuLSIF
     - Same estimator as the authors' code.
     - The AUC of the paper is not found again.
   * - SeededBinSeg
     - The penalty is an absolute value, in the units of the series.
     - The criterion assumes noise without autocorrelation.
   * - SST
     - Guided only.
     - The score is blind at both ends of the series.
   * - tGLAD
     - The solver is written from the three papers. It takes correlations,
       bounds the smallest eigenvalue and counts each pair of channels once.
     - On a single channel, a case outside the papers, it finds too many
       changes in stationary noise.
   * - Trend filtering
     - Each channel is fitted alone; the changes of slope of all channels are
       kept.
     - A penalty shared by the channels would be another model.

State detectors
---------------

.. list-table::
   :header-rows: 1
   :widths: 18 52 30

   * - Detector
     - Choice
     - Limit or open question
   * - Gaussian HMM
     - Independent channels in each state, no model of the durations.
     - Can alternate quickly between states. The number of states found can
       reach the maximum allowed.
   * - HDP-HSMM
     - The expected duration of a segment is a third of the series by default.
       ``n_change_points`` or ``dur_mean`` changes it. They guide the model
       without imposing a count.
     - The default suits a few long segments, and merges many short ones.
   * - Hidalgo
     - Points without a confident state get the label ``-1``. The dimension is
       bounded by 200.
     - Two states of the same intrinsic dimension are not separated, even if
       their means differ.
   * - Laplacian
     - Uses spectral features and the cosine similarity, and tsseg's own rule
       for the number of states. Constant channels are ignored.
     - Does not see changes of amplitude. The Euclidean version of the paper is
       not available. The cost grows quickly with the number of frames: see
       ``step`` on the :doc:`page of the detector </detectors/laplacian>`.
   * - SNLDS
     - Experimental.
     - Quality still to be shown on several seeds and datasets.
   * - TICC
     - A label is given to the first point of each window. A parameter without
       effect raises a warning and will be removed.
     -
   * - Time2State, E2USD
     - Long windows by default.
     - A window that contains a change is often misplaced, and the length of the
       window explains only a part of it.

Online detectors
----------------

.. list-table::
   :header-rows: 1
   :widths: 18 52 30

   * - Detector
     - Choice
     - Limit or open question
   * - Bagel
     - Same way to merge the slopes as the authors' code. After an alarm, the
       prior starts again, and the past weighs at most about 100 points in the
       variance. The budget counts the "no change" hypothesis.
     - The defaults come from the simulation of the paper and do not guarantee
       1% of false alarms elsewhere. The time can grow with the square of the
       length of a segment.
   * - BOCD
     - An alarm is raised when the most probable segment starts far enough after
       the previous change and the probability of a change reaches 0.99.
     - Assumes Gaussian channels. The priors are in the units of the series,
       unless its first points are used to scale it.
   * - ChangeFinder online
     - The automatic threshold forgets old scores at the rate of the models, and
       no alarm is raised on the first 100 scores.
     - After an extreme outlier, or a constant start, changes are missed for a
       while.
   * - ClaSS
     - The first points only fill the window: no alarm can come from them.
     -
   * - FLOSS
     - The curve is read on the points since the last change, a rule of tsseg:
       the paper gives none. ``restart=False`` reads the whole window, as in a
       published evaluation.
     - Changes closer than about 300 points are missed.
   * - FOCuS
     - The noise level is known or estimated on the first points. After a
       change, the threshold is raised, then comes back slowly. With several
       channels, a faster and approximate search is available.
     - The threshold does not adapt to the number of channels. Memory grows
       with the stream.
   * - GridCP
     - The change is placed on a grid of past positions.
     - The threshold depends on the score, the penalty and the length of the
       stream.
   * - mSSA-CPD
     - The positions are those of the alarms, not of the changes. With the
       moving base, the parameters are estimated again during a run.
     - The scores of the paper are not found again: mean F1 of 0.361 and 0.417
       (fixed and moving base) instead of 0.740 and 0.856. A normalisation that
       the paper does not describe explains a part of it. See
       :ref:`mssa-mixed-evidence`.
   * - NEWMA
     - The forgetting rates come from the formula of the paper. The position of
       an alarm is the start of the excursion.
     - The default threshold is not calibrated for a rate of false alarms.
   * - NP-FOCuS
     - The quantiles are learned again after each alarm. Each threshold is
       calibrated on its own statistic.
     - Fixed quantiles would be another version.
   * - OCD
     - The mean before the change is estimated, and the detector starts again after
       each alarm. The paper treats one change with a known mean.
     - Assumes Gaussian and independent channels.

No default threshold is calibrated for real streams. The settings measured in
`PR 248 <https://github.com/fchavelli/tsseg/pull/248>`_ hold for white noise only.
:ref:`online-threshold` explains how to set a threshold on your own data.
