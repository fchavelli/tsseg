"""Reproduction of the ClaSS evaluation on the TSSB benchmark.

Publication: A. Ermshaus, P. Schäfer and U. Leser, *Raising the ClaSS of
Streaming Time Series Segmentation*, PVLDB 17(8):1953-1966, 2024. Section 4.3
reports a mean Covering of 81.2% over the 107 series of TSSB and UTSA
(Table 3); the per-benchmark figures are on the authors' website only. The
authors' repository (ermshaua/classification-score-stream, commit
``704b3de``) publishes the per-series results of their code on the 75 TSSB
series (``experiments/competitor_TSSB/ClaSS.csv.gz``): mean Covering 0.807,
which this test takes as the reference. UTSA is not downloadable as a pinned
archive and is not used.

Protocol (authors' ``benchmark/utils.py``): one point at a time, default
parameters, warm-up of ``min(10_000, n)`` points (here ``predict``, which
ends the warm-up with a shorter series), Covering of the final change points
against the annotated ones.

Result (2026-11-29): mean Covering 0.838 on the 75 series, 3.1 points above
the authors' 0.807. The detector reproduces claspy 0.2.8 exactly (same
change points and detection times, ``tests/algorithms/
test_class_streaming.py``). claspy departs from the authors' code in its
significance test (all labels; the authors resample 1,000 with replacement,
seed 2357, paper Section 3.3), its split selection (no edge guard) and the
start of the next segment, so per-series results differ and an exact match
is not expected (an independent review measured 0.848 with the authors' edge
guard restored). Tolerance: the mean must not fall more than 2 points below
the authors' (a margin for these departures, which move per-series results
both ways), and must stay within 0.002 of
the value observed here (deterministic code; margin for numba ``fastmath``
on another CPU). Runtime about 3 minutes (TSSB download: 10 MB).
"""

from __future__ import annotations

import numpy as np
import pytest

from tests.reproduction._data import fetch
from tsseg.algorithms import ClaSSDetector
from tsseg.metrics import Covering

pytestmark = pytest.mark.reproduction

#: Mean Covering of the authors' code on the 75 TSSB series.
REFERENCE_COVERING = 0.807
#: Mean Covering of this detector (2026-11-29, reference machine).
OBSERVED_COVERING = 0.8381
#: Largest shortfall accepted below the authors' mean.
SHORTFALL = 0.02
#: Regression margin around the observed mean.
TOLERANCE = 0.002


def _load_tssb():
    paths = fetch("tssb")
    folder = next(p.parent for p in paths if p.name == "desc.txt")
    rows = [line.strip().split(",") for line in (folder / "desc.txt").open()]
    for row in rows:
        name, cps = row[0], np.asarray(row[2:], dtype=np.int64)
        yield name, np.loadtxt(folder / f"{name}.txt"), cps


def test_class_tssb_mean_covering():
    metric = Covering()
    scores = {}
    for name, X, cps in _load_tssb():
        pred = ClaSSDetector().fit_predict(X)
        scores[name] = metric.compute(cps, pred, n_timepoints=X.shape[0])["score"]
    mean = float(np.mean(list(scores.values())))
    print(f"ClaSS TSSB: {len(scores)} series, mean Covering {mean:.4f}")
    for name, value in scores.items():
        print(f"  {name}: {value:.3f}")
    assert len(scores) == 75
    assert mean >= REFERENCE_COVERING - SHORTFALL
    assert abs(mean - OBSERVED_COVERING) <= TOLERANCE
