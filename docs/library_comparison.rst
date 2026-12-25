.. _library-comparison:

Comparison with other libraries
===============================

Several Python libraries segment time series. This page says what each one offers, and
compares results, speed and memory where they solve the same problem as tsseg. It uses
the latest releases on 24 December 2026, and the development version of tsseg.

What each library offers
------------------------

.. list-table::
   :header-rows: 1
   :widths: 22 11 10 10 11 36

   * -
     - Change points
     - States
     - Online
     - Metrics
     - Not in tsseg
   * - tsseg
     - 28
     - 10
     - 12
     - 12
     -
   * - `ruptures <https://github.com/deepcharles/ruptures>`_ 1.1.10
     - 6
     - –
     - –
     - 5
     - kernel searches in C; autoregressive, piecewise linear, rank and Mahalanobis costs
   * - `aeon <https://github.com/aeon-toolkit/aeon>`_ 1.7.0
     - 6
     - 2
     - –
     - 3
     - classification, clustering, regression and other time series tasks
   * - `skchange <https://github.com/NorskRegnesentral/skchange>`_ 0.18.0
     - 5
     - –
     - –
     - 9
     - anomalous segments, penalties calibrated on data, 28 costs and tests
   * - `claspy <https://github.com/ermshaua/claspy>`_ 0.2.8
     - 1
     - 1
     - 1
     - –
     -
   * - `stumpy <https://github.com/stumpy-dev/stumpy>`_ 1.14.1
     - 1
     - –
     - 1
     - –
     - matrix profile tools, on several machines or GPUs
   * - `changeforest <https://github.com/mlondschien/changeforest>`_ 1.2.1
     - 1
     - –
     - –
     - –
     -

The columns count the methods and metrics in the public interface. *States* are
segments that can come back under the same label. Random baselines are left out.
stumpy and changeforest are also used by tsseg, in :doc:`FLUSS <detectors/fluss>` and
:doc:`changeforest <detectors/changeforest>`.

tsseg also checks that your own detector follows its interface, with
:func:`tsseg.testing.check_segmenter`.

Same results
------------

On the 15 tasks of the next table, all the libraries return the same change points, and
the same states for CLaP.

On 800 other random problems, tsseg returns the change points of ruptures in 777. The
two implementations of tsseg, with and without Numba, always agree. The 23 differences
come from:

* the cosine cost, 21 problems. ruptures counts 0 instead of 1 for the similarity of a
  point with itself, so its penalty is higher than asked. With PELT, tsseg finds the
  better optimum in all 18 cases. In 3 cases, Window finds fewer change points than
  ruptures;
* the RBF cost, 2 problems with Window. ruptures bounds the distances between points,
  tsseg does not.

ClaSP and FLUSS also give the change points of claspy and stumpy on 10 random series
each.

Speed
-----

Processor time of one call, after the first one, on one core:

.. csv-table::
   :file: ../benchmarks/libraries/results/table.csv
   :header-rows: 1
   :widths: 18 18 14 50

* With Numba, tsseg is 3 to 350 times faster than the Python classes of ruptures. The C
  search of ruptures (``KernelCPD``) is faster still: about 8 times for the L2 cost, 1.6
  times for the RBF cost.
* ClaSP, CLaP, FLUSS, GGS and ClaSS take about the same time as in the library they come
  from.
* **The first call is slower.** Numba compiles the code the first time a method is used:
  3 to 5 seconds for PELT, DynP, BinSeg, BottomUp and Window, import included. In later
  sessions, the first call takes about 0.2 seconds. ClaSP, CLaP and FLUSS compile again
  in each session, for 15 to 25 seconds, in the other libraries too.
* tsseg takes about one second to import, ruptures half as long.

tsseg uses about 190 MiB of memory for the searches of ruptures, and ruptures about
80 MiB. Most of it is Numba, scikit-learn, SciPy and pandas. The other libraries built
on them use about as much.

Online detectors
----------------

Points processed per second on one core, with the default settings. A stream can arrive
point by point or in blocks. BAGEL takes one channel only.

.. csv-table::
   :file: ../benchmarks/libraries/results/online.csv
   :header-rows: 1

When to use another library
---------------------------

* For one kernel search on long series, where speed matters most: ruptures.
* For anomalous segments, or a penalty set from a false alarm rate: skchange.
* For classification or clustering of whole series: aeon.
* For motifs, or series too long for one machine: stumpy.

How it was measured
-------------------

Simulated series, one core of an Intel Xeon Gold 5218, on a machine used for nothing
else, Python 3.12, one thread. Each time is a median over three new processes, except the
first use of a method, measured once. The settings make the libraries solve the same
problem. For IGTS, aeon receives the series already scaled, with the extra channels that
tsseg builds itself. This page says nothing about which method finds the best change
points: for that, see `TSB-SEG <https://github.com/fchavelli/TSB-SEG>`_.

The programs, versions and measurements are in
`benchmarks/libraries <https://github.com/fchavelli/tsseg/tree/main/benchmarks/libraries>`_.
