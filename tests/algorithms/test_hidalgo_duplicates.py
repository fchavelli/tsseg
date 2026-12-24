# SPDX-License-Identifier: AGPL-3.0-only
"""HidalgoDetector: duplicated rows must not stall the Gibbs sampler.

A point whose nearest neighbour is a copy of it has no defined distance ratio;
the detector sets that ratio to 1. A manifold made of such points has a
posterior on its dimension whose mode lies beyond 200, the upper bound of the
rejection sampler of the dimension. The sampler compared each proposal with
the density at the unconstrained mode, so it almost never accepted one: a
constant series, or a series quantised coarsely enough to repeat rows, kept
``fit`` running indefinitely.

The fits run in a subprocess with a timeout, so that a regression fails
instead of hanging the test session.
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

SCRIPT = textwrap.dedent(
    """
    import numpy as np
    from tsseg.algorithms import HidalgoDetector

    X = {series}
    detector = HidalgoDetector(K_states={k}, n_iter=100, burn_in=0.8, seed=0)
    labels = detector.fit_predict(X)
    print([len(labels), int(labels.min()), int(labels.max())])
    """
)

SERIES = {
    # 300 identical rows: all in one manifold, posterior mode near 300
    "constant": "np.tile([3.0, -1.0], (300, 1))",
    # two plateaus with rounding noise: many repeated rows in each
    "quantised": (
        "np.round(np.repeat([[0.0, 1.0], [1.0, 0.0]], 250, axis=0)"
        " + np.random.default_rng(0).normal(0, 0.02, (500, 2)), 1)"
    ),
}


def _fit(series: str, k: int) -> list[int]:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT), env.get("PYTHONPATH", "")])
    try:
        result = subprocess.run(
            [sys.executable, "-c", SCRIPT.format(series=SERIES[series], k=k)],
            capture_output=True,
            text=True,
            env=env,
            cwd=ROOT,
            timeout=120,
        )
    except subprocess.TimeoutExpired:
        pytest.fail(f"HidalgoDetector did not finish on the {series} series")
    assert result.returncode == 0, result.stderr[-2000:]
    return ast.literal_eval(result.stdout.strip().splitlines()[-1])


@pytest.mark.slow
@pytest.mark.parametrize(
    ("series", "k", "n"), [("constant", 1, 300), ("quantised", 2, 500)]
)
def test_duplicated_rows_do_not_stall_the_sampler(series, k, n):
    length, low, high = _fit(series, k)

    assert length == n
    # -1 marks points without a confident manifold (documented)
    assert -1 <= low <= high < k
