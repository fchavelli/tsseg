# SPDX-License-Identifier: AGPL-3.0-only
"""One implementation on one task, in one process. Prints one JSON line.

Usage: worker.py TASK IMPLEMENTATION SECONDS. SECONDS bounds the repeated calls.
Library and compiled-code loading is timed apart from the first call.
"""

import hashlib
import json
import resource
import sys
import time

import numpy as np
import tasks


def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def change_points(out, n):
    if len(out) == n:  # labels
        return (np.flatnonzero(np.diff(out)) + 1).tolist()
    return [int(v) for v in out]


task, name, budget = sys.argv[1], sys.argv[2], float(sys.argv[3])
data, implementations = tasks.TASKS[task]
X = data()
row = {
    "task": task,
    "implementation": name,
    "n": len(X),
    "d": X.shape[1],
    "input": hashlib.sha256(X.tobytes()).hexdigest()[:16],
    "peak_before_mib": round(peak(), 1),
}
try:
    start = time.perf_counter()
    run = implementations[name]()
    row["import_s"] = time.perf_counter() - start
    walls, cpus, outputs = [], [], set()
    while len(walls) < 2 or (sum(walls) < budget and len(walls) < 30):
        w, c = time.perf_counter(), time.process_time()
        out = run(X)
        walls.append(time.perf_counter() - w)
        cpus.append(time.process_time() - c)
        outputs.add(tuple(change_points(out, len(X))))
    assert len(outputs) == 1, f"output changes between calls: {outputs}"
    row.update(
        first_wall_s=walls[0],
        first_cpu_s=cpus[0],
        wall_s=walls[1:],
        cpu_s=cpus[1:],
        output=list(outputs.pop()),
        peak_mib=round(peak(), 1),
    )
    if len(out) == len(X):
        row["labels"] = hashlib.sha256(
            np.unique(out, return_inverse=True)[1].astype(np.int64).tobytes()
        ).hexdigest()[:16]
except Exception as error:
    row["error"] = f"{type(error).__name__}: {error}"[:300]
print(json.dumps(row))
