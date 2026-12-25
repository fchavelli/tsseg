.. _detector-integration-policy:

Accepting a new detector
========================

This page says what tsseg checks before it accepts a detector, or a change to
one. The steps to write the code are in :doc:`contributing`, and the choices
already made for each detector in :doc:`integration_decisions`.

Accepting a detector means that it computes what its page says, through the
common interface. It does not mean that the method works well on every series.

What the page of the detector says
----------------------------------

* The question it answers, and the model or distance behind it.
* The paper and the code it comes from, with the version and the license.
* Every difference from them: another default value, another way to combine
  channels, another way to choose the number of changes.
* The input it accepts: number of channels, missing values, minimum length.
* Guided mode: the parameter that takes the number of change points or states,
  and whether this number is exact, a target or an upper bound.
* Which parameter wins when several are given, and which have no effect.
* What makes two runs differ, and the parameter that fixes the seed.
* Its cost in time and memory.
* For an online detector: the warm-up, what it keeps in memory, what happens
  after an alarm, and the difference between the estimated change
  (``position``) and the time of the alarm (``detection_time``).

What the tests show
-------------------

* :func:`tsseg.testing.check_segmenter` passes.
* The numbers are right: compare them with a calculation by hand, with the
  authors' code or with a published experiment. A test on the shape of the output
  shows none of this.
* The input array is left as it was, and a second ``predict`` on other data gives
  the result for these data.
* An online detector gives the same alarms for any split of the stream, and
  after it is saved and loaded again.
* A failure of the computation raises an error. An empty result means that no
  change was found, nothing else.

When something looks wrong
--------------------------

Find out first which of these it is:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Case
     - What to do
   * - A bug
     - Write a test that fails, fix the bug and keep the test. A crash in a
       dependency counts as a bug.
   * - A limit of the method
     - Describe it on the page, with an example. Another model is a new
       feature, not a fix.
   * - A choice made by tsseg
     - Name it on the page and test it.
   * - A result of the paper that is not found again
     - Say what was run and what was obtained. This alone does not prove a bug.

If a fix changes the output, the changelog says which results to compute again.
A correct fix can lower the scores. Do not relax a test of quality to hide it.

Experimental detectors
----------------------

A detector is called *experimental* on its page when its interface is settled but
the evidence is incomplete, for example when a published result is not found
again. A detector whose output is known to be wrong on accepted input is not
merged.
