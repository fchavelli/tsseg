# SPDX-License-Identifier: AGPL-3.0-only
"""Reproduction of the streaming evaluation of FLOSS on the TSSB benchmark.

Publications: S. Gharghabi et al., *Matrix Profile VIII: Domain Agnostic
Online Semantic Segmentation at Superhuman Performance Levels*, ICDM 2017
(FLOSS, Section III-C). The paper evaluates FLOSS only by its speed and by
the three lowest values of its curve on one PAMAP trace (Section IV-K); it
reports no score of its online alarms. TSSB contains the paper's
segmentation datasets (UCR-SEG) among its 75 series. A. Ermshaus, P.
Schäfer and U. Leser, *Raising the ClaSS of Streaming Time Series
Segmentation*, PVLDB 17(8), 2024, evaluates FLOSS (``stumpy.floss``) as a
streaming competitor and publishes its per-series results on TSSB
(repository ermshaua/classification-score-stream, commit ``704b3de``,
``experiments/competitor_TSSB/FLOSS.csv.gz``, BSD-3-Clause): mean Covering
0.4845, the reference of this test.

Protocol of that benchmark (``benchmark/utils.py`` and
``src/competitor/FLOSS.py``): the window size of each series given by TSSB,
threshold 0.45, exclusion factor 5, a sliding window of ``min(10_000, n)``
points, one point at a time, Covering of the final change points.
``FLOSSDetector(restart=False).predict`` with ``window_size`` from TSSB
follows it with its other defaults (on a series shorter than the window, one
extraction on the curve of the whole series). A second test measures the
default rule of tsseg (``restart=True``), which is not that of a publication.

Result (2026-11-30): mean Covering 0.4799 (tsseg ``Covering``; the same
metric gives 0.4845 on the published change points, the published value).
On the 67 series of at most 10,000 points, 46 give the published change
points exactly; the other 21 all do once the first-window curve is computed
with the wrapper's indices, which are shifted by one point (it subtracts one
from the right neighbour indices before the first update; the detector
does not, and a test checks its alignment with the streamed curves). Mean
Covering on these 67 series: 0.4959 (published 0.4954). On the 8 longer
series, 5 are identical; Crop, NonInvasiveFetalECGThorax1 and 2 differ
(0.256, 0.402, 0.392 against 0.359, 0.555, 0.513), because the wrapper
accepts a change point found later before the last one when it is far from
every earlier one, which the online contract of tsseg forbids (events are
final, positions increase). Tolerance: the mean must not fall more than
1 point below the published one (margin for these two departures), at
least 46 short series must match exactly, and the mean must stay within
0.002 of the value observed here (deterministic code). Runtime about
2.5 minutes (TSSB download: 10 MB).
"""

from __future__ import annotations

import ast

import numpy as np
import pandas as pd
import pytest

from tests.reproduction._data import fetch
from tsseg.metrics import Covering

pytestmark = pytest.mark.reproduction
pytest.importorskip("stumpy")

from tsseg.algorithms import FLOSSDetector  # noqa: E402

#: Mean Covering of the published FLOSS results on the 75 TSSB series.
REFERENCE_COVERING = 0.4845
#: Mean Covering of this detector (2026-11-30, reference machine).
OBSERVED_COVERING = 0.4799
#: Mean Covering of the default rule, ``restart=True`` (2026-12-30).
OBSERVED_COVERING_RESTART = 0.6223
#: Largest shortfall accepted below the published mean.
SHORTFALL = 0.01
#: Regression margin around the observed mean.
TOLERANCE = 0.002
#: Series of at most 10,000 points with the published change points.
MIN_IDENTICAL_SHORT = 46


def _load_tssb():
    paths = fetch("tssb")
    folder = next(p.parent for p in paths if p.name == "desc.txt")
    rows = [line.strip().split(",") for line in (folder / "desc.txt").open()]
    for row in rows:
        name, width, cps = row[0], int(row[1]), np.asarray(row[2:], dtype=np.int64)
        yield name, width, np.loadtxt(folder / f"{name}.txt"), cps


def test_floss_tssb_mean_covering():
    published = pd.read_csv(fetch("class-floss-tssb"), index_col=0)
    metric = Covering()
    scores, identical_short = {}, 0
    for name, width, X, cps in _load_tssb():
        pred = FLOSSDetector(window_size=width, restart=False).predict(X)
        n = X.shape[0]
        scores[name] = metric.compute(cps, pred, n_timepoints=n)["score"]
        theirs = np.sort(ast.literal_eval(published.loc[name, "found_cps"]))
        if n <= 10_000 and np.array_equal(pred, theirs):
            identical_short += 1
    mean = float(np.mean(list(scores.values())))
    print(f"FLOSS TSSB: {len(scores)} series, mean Covering {mean:.4f}")
    print(f"  series of at most 10,000 points identical: {identical_short}")
    for name, value in scores.items():
        print(f"  {name}: {value:.3f}")
    assert len(scores) == 75
    assert mean >= REFERENCE_COVERING - SHORTFALL
    assert identical_short >= MIN_IDENTICAL_SHORT
    assert abs(mean - OBSERVED_COVERING) <= TOLERANCE


def test_floss_tssb_default_rule():
    metric = Covering()
    scores = []
    for _, width, X, cps in _load_tssb():
        pred = FLOSSDetector(window_size=width).predict(X)
        scores.append(metric.compute(cps, pred, n_timepoints=X.shape[0])["score"])
    mean = float(np.mean(scores))
    print(f"FLOSS TSSB, curve since the last change point: mean Covering {mean:.4f}")
    assert len(scores) == 75
    assert abs(mean - OBSERVED_COVERING_RESTART) <= TOLERANCE
