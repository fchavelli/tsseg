Choosing a detector
===================

Four questions narrow the choice. The tables at the end of this page answer
them for every detector, and so does ``tsseg.list_detectors`` from Python (see
:ref:`list-detectors`); both follow the tags and constructors of the code.

1. **Change points or states?** A change point detector returns where the
   behaviour of the series changes (sorted indices). A state detector returns
   one label per time point, the same label for segments in the same regime.
   A state detector also gives change points, where its labels change
   (:func:`tsseg.algorithms.utils.extract_cps`); the reverse needs a clustering of
   the segments.
2. **A whole series or a stream?** Offline detectors segment a complete
   series. Online detectors take the points as they arrive and report each
   change once, after a delay (see :ref:`online-detectors`).
3. **Do you know how many change points or states there are?**
   *Non-guided* detectors find this number themselves. *Guided* ones take it
   through the constructor parameter named in the column *Guided by*, or
   through :func:`tsseg.algorithms.utils.set_supervision` (see
   :doc:`index`). A detector with *no* under *Non-guided* needs it.
4. **What can you install?** *core* detectors run with ``pip install tsseg``;
   the others name the extra they need, as in ``pip install "tsseg[torch]"``
   (see :doc:`../guides/installation`).

The column *Channels* tells whether a detector takes univariate series (one
channel), multivariate ones or both. *Time* is the time complexity of one run
as implemented, with the default settings: *n* points, *d* channels, *ℓ*
window length, :math:`n_{\mathrm{CP}}` change points, :math:`n_{\mathrm{S}}`
states (other letters are defined on the page of the detector); epoch and
iteration counts are left out. A term in :math:`n^2` or :math:`n^3` makes long
series expensive. The :doc:`taxonomy <../taxonomy>` places the same detectors
by how they search for a segmentation and what makes a segment homogeneous.

What TSB-SEG recommends
-----------------------

`TSB-SEG <https://github.com/fchavelli/TSB-SEG>`_ (NeurIPS 2026) evaluates 26
of these detectors on 592 labelled series from 8 datasets (human activity,
industrial monitoring, general purpose), with their default configuration and
with a parameter grid, with and without the true number of change points or
states. Its findings:

* **No detector dominates.** The best one depends on the task, on whether the
  number of change points or states is given, and on the dataset. Tuning per
  dataset is decisive: for several change point detectors, the best and the
  worst configurations of the grid differ by 0.35 to 0.50 Bidirectional
  Covering. Tuning a single window, penalty or threshold captures most of the
  gain.
* **Change points: start with the fast penalised detectors.**
  :doc:`PELT <pelt>`, :doc:`BinSeg <binseg>` and :doc:`BottomUp <bottomup>`,
  or :doc:`DynP <dynp>` when the number of change points is known, are the
  safest choice and scale to long series. :doc:`ClaSP <clasp>` is preferable
  on univariate series with few events.
* **States:** :doc:`CLaP <clap>` leads on simple series,
  :doc:`Time2State <time2state>` and :doc:`E2USD <e2usd>` on complex
  multivariate and long ones.
* **Give the number when you know it.** Knowing the number of change points
  or states helps most detectors.

A starting point along these lines, on a motion capture recording bundled
with tsseg (``load_mocap``, see :doc:`../datasets`; 4,579 points, 4
channels, 6 change points, 4 states):

.. code-block:: python

   from tsseg import load_mocap
   from tsseg.algorithms import ClapDetector, DynpDetector, PeltDetector

   X, y = load_mocap(trial=0)

   PeltDetector().fit_predict(X)  # 13 change points
   DynpDetector(n_cps=6).fit_predict(X)  # the number is known: 6
   ClapDetector().fit_predict(X)  # 3 states; needs tsseg[accelerators,aeon]

The default penalty of PELT, BinSeg, BottomUp and Window is a coefficient of 10
on :math:`\log(n)` times the cost of one point (``pen_scale="bic"``), which
carries across lengths, units and numbers of channels. Tune this coefficient
from there. A ``penalty`` given without ``pen_scale="bic"`` is an absolute value
on the cost: 10 returns 826 change points on this recording (see the
:doc:`PELT page <pelt>`).

The benchmark ran tsseg 0.3.1. Since then, the default outputs of BOCD,
ChangeFinder, FLUSS, TICC and TIRE have changed and those of ESPRESSO may
have (fixes and new defaults, see the :doc:`changelog <../changelog>`), so
their TSB-SEG scores describe the 0.3.1 versions. The default penalty of PELT,
BinSeg and BottomUp has changed too; their results with a given penalty have not. Detectors marked *–* in the
column *TSB-SEG* were not evaluated by the benchmark. In that column, *main*
marks the main pool, run on every series and ranked, and *extended* the
methods that cannot run on every series. Every run of the benchmark is
published (CC BY 4.0) in its repository.

.. _list-detectors:

From Python
-----------

:func:`tsseg.list_detectors` answers the same questions in code. It imports no
detector and no optional dependency. For the state detectors that accept
several channels and run on this machine:

.. code-block:: python

   import tsseg

   found = tsseg.list_detectors(
       detector_type="state_detection", multivariate=True, available=True
   )
   for info in found:
       print(info["name"], info["guided_by"])

   detector_class = getattr(tsseg.algorithms, found[0]["name"])

What to install for the others:

.. code-block:: python

   for info in tsseg.list_detectors(available=False):
       print(info["name"], f"tsseg[{','.join(info['extras'])}]")

The records are plain dictionaries: ``json.dumps(tsseg.list_detectors())``
exports them, and ``pandas.DataFrame(tsseg.list_detectors())`` makes a table.
They also hold ``RandomDetector``, a baseline that the tables below leave out.

.. autofunction:: tsseg.list_detectors

Offline change point detectors
------------------------------

.. tsseg-capabilities:: cpd

Online detectors
----------------

All online detectors are change point detectors without a guided mode.
*Memory* (tag ``online:memory``) tells how their state grows with the stream:
*constant*, bounded by a *window*, or *growing* with the number of points
seen. *Time* is the total over a stream of *n* points.

.. tsseg-capabilities:: online

State detectors
---------------

.. tsseg-capabilities:: sd
