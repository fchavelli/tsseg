# SPDX-License-Identifier: AGPL-3.0-only
"""Reproduction of FOCuS on the AWS Cloudwatch series of the paper.

Publication: G. Romano, I. A. Eckley, P. Fearnhead and G. Rigaill, *Fast
Online Changepoint Detection via Functional Pruning CUSUM Statistics*, JMLR
24(81):1-36, 2023. Section 3 claims that FOCuS computes the likelihood ratio
statistic of a change in mean (equation (11)) exactly, at a cost of about
``log(n)`` candidates per point (Theorem 4). Section 5 applies FOCuS to the
ten Amazon CPU utilisation series of the Numenta Anomaly Benchmark (NAB,
Figure 9), with the robust biweight loss (R-FOCuS, Section 4.1), and reports
precision 0.58 and recall 0.82 (Table 1).

Protocol: the ten series of the paper (NAB commit ``ea702d7``), each divided
by the standard deviation of its first 15% (the anomaly-free part that the
paper allows for tuning, Section 5). (1) Exactness: at every point, the
statistic of one FOCuS run equals the brute-force maximum of equation (11)
over all change times, to a relative 1e-9 (floating point: the brute force
sums the same points in another order); the candidates kept stay few. (2)
Detection, for the record: ``FOCuSDetector`` with its defaults (threshold 20,
restart at each detected change), scored as in the paper (a detection is
correct within 0.05 n of a labelled anomaly; detections in the first 15%,
the probation period, are not counted (Figure 9); recall = labelled
anomalies with a correct detection, precision = detections that are
correct).

Result (2026-12-03): (1) passes on the ten series: largest relative error
4.4e-11 (the brute force sums raw points, FOCuS centres each run), at most
39 candidates per point (4,032 points per series). (2) is
not a reproduction of Table 1: the paper's R-FOCuS caps the loss of outlying
points and tunes the threshold per series on the first 15% (Appendix D),
neither of which this detector does. The Gaussian statistic reacts to the
point outliers and level bursts of these series: recall 16/17 = 0.94 but
precision 157/483 = 0.33. The paper's text swaps the definitions of
precision and recall (Section 5), but its Table 1 matches the usual ones
(7 false detections), which this test uses. The official package (focus-cpt, compiled C++) was not run: no wheel
is published and its outputs are not compared. Runtime about 10 seconds
(download: 1.2 MB).
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from tests.reproduction._data import fetch
from tsseg.algorithms import FOCuSDetector
from tsseg.algorithms.focus.detector import _FOCuSRun

pytestmark = pytest.mark.reproduction

SERIES = [
    "ec2_cpu_utilization_24ae8d",
    "ec2_cpu_utilization_53ea38",
    "ec2_cpu_utilization_5f5533",
    "ec2_cpu_utilization_77c1ca",
    "ec2_cpu_utilization_825cc2",
    "ec2_cpu_utilization_ac20cd",
    "ec2_cpu_utilization_c6585a",
    "ec2_cpu_utilization_fe7f93",
    "rds_cpu_utilization_cc0c53",
    "rds_cpu_utilization_e47b3b",
]
#: Relative tolerance of the exactness check.
RTOL = 1e-9
#: Fraction of each series that the paper allows for tuning.
TRAINING = 0.15
#: Detection window of the NAB protocol, as a fraction of the length.
WINDOW = 0.05
#: Observed detection counts (2026-12-03): correct anomalies, labelled
#: anomalies, correct detections, detections.
OBSERVED = (16, 17, 157, 483)


def _load(name, labels):
    frame = pd.read_csv(fetch(f"nab-{name}"))
    x = frame["value"].to_numpy(dtype=float)
    stamps = pd.to_datetime(frame["timestamp"])
    anomalies = [
        int(np.flatnonzero(stamps == pd.Timestamp(a))[0])
        for a in labels[f"realAWSCloudwatch/{name}.csv"]
    ]
    sigma = float(x[: int(TRAINING * x.shape[0])].std())
    return x, sigma, anomalies


@pytest.fixture(scope="module")
def nab():
    labels = json.loads(fetch("nab-labels").read_text())
    return {name: _load(name, labels) for name in SERIES}


def test_statistic_is_exact_on_the_paper_series(nab):
    for name, (x, sigma, _) in nab.items():
        z = x / sigma
        S = np.cumsum(z)
        run = _FOCuSRun()
        worst, most = 0.0, 0
        for t in range(1, z.shape[0] + 1):
            stat, _ = run.update(float(z[t - 1]))
            most = max(most, run.n_candidates())
            if t == 1:
                expected = 0.0
            else:
                k = np.arange(1, t)
                Sk = S[: t - 1]
                values = Sk**2 / k + (S[t - 1] - Sk) ** 2 / (t - k) - S[t - 1] ** 2 / t
                expected = max(0.0, float(values.max()))
            worst = max(worst, abs(stat - expected) / max(1.0, abs(expected)))
        assert worst <= RTOL, (name, worst)
        # about 2 * log(n) candidates per side (Theorem 4), both sides kept
        assert most <= 6 * np.log(z.shape[0]), (name, most)


def test_detections_on_the_paper_series(nab):
    hit = total_anomalies = correct = detections = 0
    for x, sigma, anomalies in nab.values():
        times = FOCuSDetector(
            sigma=sigma, n_calibration=0, raise_after_change=False
        ).update(x)["detection_time"]
        times = times[times >= int(TRAINING * x.shape[0])]  # probation period
        window = int(WINDOW * x.shape[0])
        hit += sum(np.any(np.abs(times - a) <= window) for a in anomalies)
        total_anomalies += len(anomalies)
        correct += sum(any(abs(t - a) <= window for a in anomalies) for t in times)
        detections += times.shape[0]
    assert (hit, total_anomalies, correct, detections) == OBSERVED
