# SPDX-License-Identifier: AGPL-3.0-only
"""Numba functions that take a function as argument must not be cached on disk.

Their cache key holds numba ``Dispatcher`` types, which compare by object
identity: a dispatcher read back from a cache index is a new object, so a new
process never finds its own key and adds one more entry to the index on every
call. numba keeps the dispatchers it rebuilds while loading an index alive only
through a deque of ``NUMBA_FUNCTION_CACHE_SIZE`` objects; once the index holds
more entries than that, saving it raises ``ReferenceError: underlying object
has vanished``, and every later process that compiles the function fails. This
is what long batch runs, one process per series on a shared ``NUMBA_CACHE_DIR``,
met with ClaSP and CLaP after a few dozen series.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import pytest

pytest.importorskip("numba")

# Runs ClaSP's split (KSubsequenceNeighbours -> _parallel_knn -> _knn, then
# _parallel_profile) and ClaSS's streaming k-NN (_knn) on a short series.
WORKER = textwrap.dedent(
    """
    import numpy as np

    from tsseg.algorithms.clap.clasp_knn import ClaSP
    from tsseg.algorithms.class_streaming.streaming_knn import (
        StreamingKSubsequenceNeighbours,
    )

    rng = np.random.default_rng(0)
    x = np.r_[np.sin(np.arange(150) / 3), rng.normal(size=150)]
    ClaSP(window_size=10, n_jobs=1).fit(x)
    knn = StreamingKSubsequenceNeighbours(n_timepoints=100, window_size=10)
    for value in x[:120]:
        knn.update(value)
    print("ok")
    """
)


def _run(cache_dir) -> subprocess.CompletedProcess:
    env = os.environ | {
        "NUMBA_CACHE_DIR": str(cache_dir),
        # The dispatchers rebuilt from an index of two or more entries no
        # longer fit: the overflow comes after two or three processes
        # instead of a few dozen.
        "NUMBA_FUNCTION_CACHE_SIZE": "2",
        "NUMBA_NUM_THREADS": "1",
    }
    return subprocess.run(
        [sys.executable, "-c", WORKER],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )


@pytest.mark.parametrize(
    "module, name",
    [
        ("tsseg.algorithms.clap.nearest_neighbour", "_knn"),
        ("tsseg.algorithms.clap.nearest_neighbour", "_parallel_knn"),
        ("tsseg.algorithms.clap.clasp_knn", "_parallel_profile"),
        ("tsseg.algorithms.class_streaming.streaming_knn", "_knn"),
    ],
)
def test_functions_taking_functions_are_not_cached(module, name):
    from numba.core.caching import NullCache

    dispatcher = getattr(__import__(module, fromlist=[name]), name)
    assert isinstance(dispatcher._cache, NullCache)


@pytest.mark.slow
def test_repeated_processes_on_one_cache_dir(tmp_path):
    for attempt in range(3):
        result = _run(tmp_path)
        assert result.returncode == 0, (
            f"process {attempt + 1} failed:\n{result.stderr[-3000:]}"
        )
        assert result.stdout.strip().endswith("ok")
