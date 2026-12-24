Comparing detectors across recordings
=====================================

Use separate recordings to choose a detector and to estimate how the chosen
configuration performs on new recordings. This example simulates six machines
with two recordings each, variable lengths, and zero, one, or two changes in
mean. The scores describe this synthetic example.

With this development version of ``tsseg`` installed, download
:download:`recording_evaluation.py <../../examples/recording_evaluation.py>`
and run it locally. From a source checkout, use the copy in ``examples/``.

.. code-block:: sh

   python recording_evaluation.py

Split by machine and fit preprocessing on training folds
--------------------------------------------------------

Choose a group that reflects what will be new at deployment. Use a machine,
site, or participant ID when multiple recordings from the same source are
related. Keep recordings and all their derived windows within the same group.
Here ``GroupShuffleSplit`` reserves two machines for the final test. The four
remaining machines go through grouped cross-validation on the development set.

Within each fold, fit ``StandardScaler`` on samples from the training
recordings. Apply those same scale and offset values to each validation
recording. Only scaler fitting pools the samples. PELT and binary segmentation
each fit and segment one complete recording at a time, as they would when given
a new recording for offline analysis. When a method learns a model across
recordings, fit that model on the training fold as well.

.. literalinclude:: ../../examples/recording_evaluation.py
   :language: python
   :pyobject: select_detector

Choose the configuration with the highest mean validation F1, with ties going
to the first candidate in the declared grid. Refit the scaler on the complete
development set and evaluate the chosen configuration once on the reserved
machines. Freeze the grid, scoring margin, and selection rule before reading
test scores. A new choice based on those scores needs a fresh test set.

Score each rater on their own annotations
-----------------------------------------

Generate one prediction per recording and compare it with each rater in turn.
The two simulated raters disagree by two samples on boundary placement and use
``-1`` where they have no annotation. Evaluate with a four-sample margin and
derive each rater's scored intervals from their labels in the original time
coordinates. F1 ignores the edges of gaps and prevents matching across a gap.

.. literalinclude:: ../../examples/recording_evaluation.py
   :language: python
   :pyobject: offline_score

Average the rater scores within a recording, then average across recordings so
each recording gets equal weight. For real data, retain per-rater scores and
coverage, and agree in advance on how to handle a reference with no usable
support. A fully annotated no-change recording is a useful control. For dense
state predictions, use the same grouping and aggregation with a state metric
such as ``StateMatchingScore`` and the rater's own ``scored_intervals``.

Use guidance available before inference
---------------------------------------

In the guided example, an operator requests exactly one change point proposal
per recording. ``DynpDetector(n_cps=1)`` takes that fixed budget even on the
no-change recordings. Report these scores under the guided protocol alongside
the non-guided scores. If the operator gives a cap, choose a method that can
return fewer proposals when the evidence supports fewer changes.

Using the reference to set each recording's count, to choose its penalty, or
to keep its best candidate is an oracle experiment. Label any such results as
oracle and keep them out of comparisons used to choose a deployment setting.

Replay streams in order and score alarm times
---------------------------------------------

The streaming example starts a fresh FOCuS detector for each held-out
recording. Its threshold and known synthetic noise scale are fixed in advance,
and start-of-stream calibration is disabled for this example. Feed arriving
samples to ``update`` in chronological order. A learned transformation must
be fitted on development data or updated causally using the observed prefix.

.. literalinclude:: ../../examples/recording_evaluation.py
   :language: python
   :pyobject: replay_alarms

Use ``OnlineF1Score(max_delay=20)`` with the complete simulated reference and
the observed sample count. Evaluate the alarms by ``detection_time`` and use
``position`` to measure localization error. Report F1, false alarms per 10,000
observed points, and delay and localization error among matches. Delay and
localization are undefined when there are no matches. The observed length
includes any warm-up, and delays are measured in samples. If the application
delivers data in batches, account for data arrival and computation time when
measuring wall-clock latency.

The online metric expects complete change-point references. For streams with
unknown annotations, define eligibility and exposure before scoring and keep
the original stream intact during replay.

Connect an external runner
--------------------------

The runner can own the splits, search, aggregation, and result storage. Use one
input record per recording with its ID, group ID, and sample array of shape
``(n_timepoints, n_channels)``. Keep rater references and masks on the scoring
side. For guided inference, include the budget available at prediction time
and its source in the run configuration.

* For an offline run, fit preprocessing on the training split, and pass a
  recording's features to ``fit_predict`` or to a trained model's ``predict``
  according to the detector's contract. Store internal change point positions
  or dense state labels with the recording ID and sample count.
* For a streaming run, feed ordered blocks to ``update`` and store the
  resulting event log and observed sample count. The event fields are
  ``position``, ``detection_time``, and ``score``. Use
  :func:`tsseg.algorithms.base_online.make_events` to reconstruct the structured
  array if the runner stores the fields separately.
* Save the split IDs, chosen parameters, guidance and scoring rules, random
  seeds, and library versions with each run. Keep per-recording scores and
  coverage so the validation and test summaries are reproducible.
