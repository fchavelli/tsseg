"""Temporary: which Rbeast routines honour the seed on the CI machines."""

import hashlib
import warnings
from collections import Counter

import numpy as np
import pytest

rb = pytest.importorskip("Rbeast")


def _model():
    with open("/proc/cpuinfo", encoding="utf-8") as f:
        text = f.read()
    name = next(line for line in text.splitlines() if line.startswith("model name"))
    return name.split(":")[1].strip(), "avx512f" in text


def _runs(cputype, x, n):
    seen, changes = Counter(), Counter()
    for i in range(n):
        o = rb.beast(
            x, start=0.0, season="none", mcmc_seed=1, quiet=True, cputype=cputype
        )
        p = np.asarray(o.trend.cpOccPr, dtype=np.float32)
        cp, pr = np.asarray(o.trend.cp, float), np.asarray(o.trend.cpPr, float)
        seen[hashlib.sha256(p.tobytes()).hexdigest()[:8]] += 1
        changes[tuple(sorted((cp[pr >= 0.1] - 1).astype(int).tolist()))] += 1
        np.linalg.svd(np.random.default_rng(i).normal(size=(60, 60)))
    return f"{len(seen)} outputs {seen.most_common(2)} changes {dict(changes)}"


def test_diagnostic():
    x = np.random.default_rng(2).normal(size=800)
    x[400:] += 1.0
    model, avx512 = _model()
    lines = [f"{c}: {_runs(c, x, 40)}" for c in ("auto", "AVX2", "sse")]
    warnings.warn(f"CPUDIAG {model} {avx512=} | " + " | ".join(lines), stacklevel=1)
