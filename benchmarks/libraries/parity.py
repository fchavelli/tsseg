# SPDX-License-Identifier: AGPL-3.0-only
"""Same change points and same objective on random problems. Usage: parity.py OUTPUT.json [N]

ruptures: every search of tsseg against the class of the same name, for four costs.
claspy and stumpy: ClaSP and FLUSS on random periodic series.
The objective of a segmentation is recomputed here from the definition of the cost, in
neither library's code. For PELT with a kernel, the C implementation of ruptures
(KernelCPD) is a third opinion.

Two differences between the libraries are known and explain the disagreements:
- cosine: ruptures leaves zeros on the diagonal of the kernel matrix instead of ones.
  A segment of L points costs L - 1 less, so each change point costs 1 more in total;
- rbf: ruptures clips the scaled squared distances to [0.01, 100], tsseg does not.
"""

import collections
import json
import sys
import warnings

import numpy as np
import ruptures as rpt
import stumpy
import tasks
from claspy.segmentation import BinaryClaSPSegmentation

from tsseg.algorithms import (
    BinSegDetector,
    BottomUpDetector,
    ClaspDetector,
    DynpDetector,
    FLUSSDetector,
    PeltDetector,
    WindowDetector,
)

warnings.simplefilter("ignore")
N = int(sys.argv[2]) if len(sys.argv) > 2 else 40
rng = np.random.default_rng(20261224)
PAIRS = {
    "PELT": (PeltDetector, rpt.Pelt),
    "DynP": (DynpDetector, rpt.Dynp),
    "BinSeg": (BinSegDetector, rpt.Binseg),
    "BottomUp": (BottomUpDetector, rpt.BottomUp),
    "Window": (WindowDetector, rpt.Window),
}
result, examples = collections.defaultdict(collections.Counter), []


def objective(X, points, model):
    """Sum of the costs of the segments, from their definition."""
    total = 0.0
    if model == "cosine":
        U = X / np.linalg.norm(X, axis=1, keepdims=True)
        K = U @ U.T
    elif model == "rbf":
        K = np.exp(-0.25 * ((X[:, None] - X[None]) ** 2).sum(-1))
    for a, b in zip([0, *points], [*points, len(X)], strict=True):
        S = X[a:b]
        if model == "l1":
            total += np.abs(S - np.median(S, axis=0)).sum()
        elif model == "l2":
            total += ((S - S.mean(axis=0)) ** 2).sum()
        else:
            total += np.trace(K[a:b, a:b]) - K[a:b, a:b].sum() / (b - a)
    return float(total)


def tidy(points, n):
    return [int(p) for p in points if 0 < p < n]


for _ in range(N):
    n, d = int(rng.integers(60, 200)), int(rng.integers(1, 4))
    changes = int(rng.integers(1, 5))
    X = tasks.mean_shifts(n, d, int(rng.integers(1 << 30)), changes)
    for model in ("l1", "l2", "rbf", "cosine"):
        min_size, jump = int(rng.integers(2, 9)), int(rng.integers(1, 6))
        params = {"gamma": 0.25} if model == "rbf" else {}
        for search, (ours, theirs) in PAIRS.items():
            pen = float(rng.uniform(0.5, 6)) * (
                1 if model in ("rbf", "cosine") else np.log(n)
            )
            common = dict(model=model, min_size=min_size, jump=jump)
            extra = {"width": 20} if search == "Window" else {}
            stop = {"penalty": pen} if search == "PELT" else {"n_cps": changes}
            their_stop = {"pen": pen} if search == "PELT" else {"n_bkps": changes}
            outs = {}
            for backend in ("numba", "python"):
                try:
                    outs[backend] = tidy(
                        ours(
                            **common,
                            **extra,
                            **stop,
                            cost_params=params or None,
                            backend=backend,
                        ).fit_predict(X),
                        n,
                    )
                except ValueError:
                    outs[backend] = "refused"
            try:
                outs["ruptures"] = tidy(
                    theirs(**common, **extra, params=params or None)
                    .fit(X)
                    .predict(**their_stop),
                    n,
                )
            except (rpt.exceptions.BadSegmentationParameters, AssertionError):
                outs["ruptures"] = "refused"
            key = f"{search} ({model})"
            result[key]["problems"] += 1
            result[key]["tsseg: both backends equal"] += outs["numba"] == outs["python"]
            if "refused" in (outs["numba"], outs["ruptures"]):
                result[key][
                    "refused by both"
                    if outs["numba"] == outs["ruptures"]
                    else "refused by one"
                ] += 1
                continue
            if search == "PELT" and model in ("rbf", "cosine") and jump == 1:
                outs["KernelCPD"] = tidy(
                    rpt.KernelCPD(model, min_size=min_size, params=params or None)
                    .fit(X)
                    .predict(pen=pen),
                    n,
                )
            total = {
                k: objective(X, v, model) + (pen * len(v) if search == "PELT" else 0)
                for k, v in outs.items()
            }
            if "KernelCPD" in outs:
                result[key]["grid of 1: KernelCPD also run"] += 1
                result[key]["grid of 1: same objective as KernelCPD"] += abs(
                    total["numba"] - total["KernelCPD"]
                ) <= 1e-9 * max(1, abs(total["numba"]))
            gap = total["numba"] - total["ruptures"]
            tie = abs(gap) <= 1e-9 * max(1, abs(total["ruptures"]))
            verdict = (
                "same change points as ruptures"
                if outs["numba"] == outs["ruptures"]
                else "other change points, same objective"
                if tie
                else "tsseg better"
                if gap < 0
                else "ruptures better"
            )
            result[key][verdict] += 1
            if outs["numba"] != outs["ruptures"]:
                examples.append(
                    dict(
                        problem=key,
                        n=n,
                        d=d,
                        min_size=min_size,
                        jump=jump,
                        **outs,
                        objective=total,
                    )
                )
for _ in range(max(N // 4, 5)):
    X = tasks.periodic(
        int(rng.integers(1200, 2000)),
        int(rng.integers(1 << 30)),
        periods=rng.choice([15, 20, 30, 40], 3),
    )
    x = X[:, 0]
    a = ClaspDetector(window_size=20, n_jobs=1).fit_predict(X).tolist()
    b = BinaryClaSPSegmentation(window_size=20, n_jobs=1).fit_predict(x).tolist()
    result["ClaSP (claspy)"].update({"problems": 1, "same change points": int(a == b)})
    a = FLUSSDetector(window_size=20, n_segments=3).fit_predict(X).tolist()
    b = sorted(
        int(v)
        for v in stumpy.fluss(
            stumpy.stump(x, m=20)[:, 1], L=20, n_regimes=3, excl_factor=5
        )[1]
    )
    result["FLUSS (stumpy)"].update({"problems": 1, "same change points": int(a == b)})
json.dump(
    {"summary": result, "differences": examples}, open(sys.argv[1], "w"), indent=1
)
for key, count in result.items():
    print(f"{key:18}", dict(count))
