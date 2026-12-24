What changed since the papers
=============================

Two papers describe earlier versions of tsseg: the demo paper [1]_ presents the
library and its web application, and the TSB-SEG benchmark [2]_ compares its
detectors on 592 series. This page lists what the library has gained since, and
the detectors whose results are no longer those of the benchmark.

.. list-table::
   :header-rows: 1
   :stub-columns: 1
   :widths: 26 24 22 28

   * -
     - Demo paper (ECML-PKDD 2026)
     - TSB-SEG (NeurIPS 2026)
     - Current version
   * - Release
     - 0.1.1, the latest when the paper was completed
     - 0.3.1
     - the one documented here
   * - Change point methods
     - 19
     - 19
     - 28
   * - State methods
     - 7
     - 7
     - 10
   * - Online detectors
     - none
     - none
     - 12
   * - Metrics
     - 10
     - 8
     - 12
   * - Python versions tested
     - 3.10 to 3.12
     - 3.10 to 3.12
     - 3.10 to 3.14
   * - Systems tested
     - Linux
     - Linux
     - Linux; installation and first examples on Windows and macOS

The first two columns count what the papers describe. The benchmark evaluates the
26 methods of the demo paper, with ChangeFinder in place of KCPD. The counts of the
last column leave out ``RandomDetector``, a baseline:

>>> from tsseg import list_detectors
>>> found = [d for d in list_detectors() if d["name"] != "RandomDetector"]
>>> sum(d["online"] for d in found)
12
>>> tasks = [d["detector_type"] for d in found if not d["online"]]
>>> tasks.count("change_point_detection")
28
>>> tasks.count("state_detection")
10

What is new
-----------

**Online detection.** The demo paper left it as future work. Twelve detectors now
read a stream in blocks of any size with ``update``. Each alarm gives the estimated
change (``position``) and the point at which it was raised (``detection_time``). A
stream can be saved and resumed. New online methods extend
:class:`~tsseg.algorithms.base_online.BaseOnlineSegmenter`. The metric
:class:`~tsseg.metrics.OnlineF1Score` counts an alarm as correct only if it comes
before a deadline. See :ref:`online-detectors`.
(`#163 <https://github.com/fchavelli/tsseg/pull/163>`__,
`#166 <https://github.com/fchavelli/tsseg/pull/166>`__)

**Thirteen methods for complete series** that the demo paper does not describe.
Change points: :doc:`BEAST <detectors/beast>`, :doc:`Cachalot <detectors/cachalot>`,
:doc:`ChangeFinder <detectors/changefinder>`,
:doc:`ChangeForest <detectors/changeforest>`, :doc:`KL-CPD <detectors/klcpd>`,
:doc:`MOSUM <detectors/mosum>`, :doc:`RuLSIF <detectors/rulsif>`,
:doc:`Seeded BinSeg <detectors/seeded_binseg>`, :doc:`SST <detectors/sst>` and
:doc:`l1 trend filtering <detectors/l1tf>`. States:
:doc:`Gaussian HMM <detectors/gaussian_hmm>`,
:doc:`Laplacian segmentation <detectors/laplacian>` and
:doc:`SNLDS <detectors/snlds>`.

**Interface.** The demo paper already describes a common ``fit``/``predict``
interface in the style of scikit-learn, but scikit-learn's ``clone`` failed on seven
detectors, PELT among them, in the versions of both papers. It now works on all of
them, alone or in a ``Pipeline``. :func:`tsseg.testing.check_segmenter` runs such
checks on a detector of your own, :func:`tsseg.list_detectors` finds those that suit
a series, and :func:`~tsseg.algorithms.utils.set_supervision` passes a known number
of changes or states to any detector that accepts one.
(`#225 <https://github.com/fchavelli/tsseg/pull/225>`__,
`#229 <https://github.com/fchavelli/tsseg/pull/229>`__,
`#231 <https://github.com/fchavelli/tsseg/pull/231>`__,
`#239 <https://github.com/fchavelli/tsseg/pull/239>`__,
`#263 <https://github.com/fchavelli/tsseg/pull/263>`__)

**Partly annotated series.** Most metrics accept ``scored_intervals``, the parts of
the series that have a reference. See :doc:`evaluation`.
(`#138 <https://github.com/fchavelli/tsseg/pull/138>`__)

**Speed.** With Numba, PELT, DynP, BinSeg, BottomUp and Window run compiled code that
returns the same segmentation. On the first 2,000 points of the MoCap sample (4
channels), PELT takes 0.02 s with the L2 cost and 0.2 s with the RBF cost, instead of
1.5 s and 1.9 s in version 0.1.1 (one thread, once compiled). Version 0.3.1 already
had this code.

**Installation.** The tests run on five versions of Python. The package is also
installed from its wheel and from its sources on Linux, Windows and macOS, with the
oldest and the latest supported dependencies on Linux.
(`#116 <https://github.com/fchavelli/tsseg/pull/116>`__,
`#250 <https://github.com/fchavelli/tsseg/pull/250>`__,
`#251 <https://github.com/fchavelli/tsseg/pull/251>`__)

.. _changed-results:

Results that differ from the benchmark
--------------------------------------

TSB-SEG pins tsseg 0.3.1. To reproduce its scores, install that version
(``pip install tsseg==0.3.1``) and follow the
`instructions of the benchmark <https://github.com/fchavelli/TSB-SEG/blob/HEAD/REPRODUCIBILITY.md>`_.

Since then, corrections and new defaults can change the output of six of its
detectors. Their scores in the benchmark describe 0.3.1, not the current version:

.. list-table::
   :header-rows: 1
   :widths: 24 60 16

   * - Detector
     - What changed
     - Since
   * - :doc:`BOCD <detectors/bocd>`
     - The probabilities of the changes were wrong. New model and new defaults.
     - 0.4.0
   * - :doc:`TIRE <detectors/tire>`
     - Scaling, Fourier features and smoothing now follow the paper.
     - 0.5.0
   * - :doc:`TICC <detectors/ticc>`
     - The last windows of the series were cut and did not count.
     - 0.5.0
   * - :doc:`FLUSS <detectors/fluss>`
     - Several channels only: the change points of the channels are merged by a new
       rule.
     - 0.5.0
   * - :doc:`ChangeFinder <detectors/changefinder>`
     - The score of a point used a variance already updated with this point.
     - 0.5.1
   * - :doc:`tGLAD <detectors/tglad>`
     - The solver was rewritten, because the license of the original excludes
       commercial use.
     - after 0.5.3

Others change in particular cases only: :doc:`ESPRESSO <detectors/espresso>` with
``chain_len`` of 3 or more, :doc:`ClaSP <detectors/clasp>` and
:doc:`CLaP <detectors/clap>` on series with a constant channel,
:doc:`E-Agglo <detectors/eagglo>` when several segmentations have the same score,
:doc:`Hidalgo <detectors/hidalgo>` on series with repeated rows, and
:doc:`TS-CP² <detectors/tscp2>` when the same object is fitted several times. The
:doc:`changelog` gives the details, and the effect of each correction when it was
measured.

The default penalty of :doc:`PELT <detectors/pelt>`, :doc:`BinSeg <detectors/binseg>`
and :doc:`BottomUp <detectors/bottomup>` changed after 0.5.3: a run without a penalty
gives other change points, a run with a given penalty the same ones.

Two metrics changed in 0.4.0. :class:`~tsseg.metrics.GaussianF1Score` now pairs the
change points optimally, so its scores can only increase, and
:class:`~tsseg.metrics.WeightedAdjustedRandIndex` can differ slightly on short series.

``KCPDDetector``, one of the 26 methods of the demo paper, was removed because it
duplicated others: :doc:`PELT <detectors/pelt>` and :doc:`DynP <detectors/dynp>` give
the same change points with a kernel cost. The changelog has the equivalent calls.

What is not new
---------------

* The metrics WARI, WNMI and SMS were introduced and evaluated in an earlier paper
  [3]_.
* The datasets, the protocol and the rankings of TSB-SEG belong to the benchmark
  [2]_. This page makes no new claim about which detector is best.

References
----------

.. [1] F. Chavelli, A. Ermshaus, F. Yang, P. Schäfer, J. Paparrizos and P. Boniol.
   *tsseg: An Interactive Toolkit for Time Series Segmentation*. ECML-PKDD 2026,
   Demo Track. `doi:10.1007/978-3-032-37685-5_41
   <https://doi.org/10.1007/978-3-032-37685-5_41>`_
.. [2] F. Chavelli, A. Ermshaus, F. Yang, P. Schäfer, J. Paparrizos and P. Boniol.
   *TSB-SEG: A Systematic Time-Series Segmentation Benchmark*. NeurIPS 2026,
   Evaluations and Datasets Track. `arXiv:2611.03039
   <https://arxiv.org/abs/2611.03039>`_
.. [3] F. Chavelli, P. Boniol and M. Thomazo. *Toward Interpretable Evaluation
   Measures for Time Series Segmentation*. NeurIPS 2025. `Proceedings
   <https://proceedings.neurips.cc/paper_files/paper/2025/hash/09425891e393e64b0535194a81ba15b7-Abstract-Conference.html>`_
