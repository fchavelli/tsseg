# SPDX-License-Identifier: AGPL-3.0-only
"""Run every cell of tasks.py. Usage: run.py PYTHON OUTPUT.jsonl WORKDIR CPU [TASK ...]

Each implementation first runs once without being recorded, so that its files are in
memory. Per task: one process per implementation with an empty Numba cache, then three
rounds of new processes that find the compiled code on disk. The order of the
implementations is drawn again in each round, and the implementations of a task
run one after the other, so that they meet the same load on the machine.
"""

import json
import os
import pathlib
import random
import subprocess
import sys
import tempfile
import time

import tasks

here = pathlib.Path(__file__).resolve().parent

python, output, workdir, cpu = (
    sys.argv[1],
    pathlib.Path(sys.argv[2]),
    sys.argv[3],
    sys.argv[4],
)
chosen = sys.argv[5:] or list(tasks.TASKS)
rng = random.Random(20261224)
threads = {
    k: "1"
    for k in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMBA_NUM_THREADS",
        "RAYON_NUM_THREADS",
    )
}


def run(task, name, cache, calls):
    """One new process: the row that ``worker.py`` prints, or the error."""
    env = {
        **os.environ,
        **threads,
        "NUMBA_CACHE_DIR": cache,
        "PYTHONPATH": str(here),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONWARNINGS": "ignore",
    }
    worker = [python, str(here / "worker.py"), task, name, calls]
    try:
        done = subprocess.run(
            ["taskset", "-c", cpu, *worker],
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
            cwd=workdir,
        )
    except subprocess.TimeoutExpired:
        return {"task": task, "implementation": name, "error": "over 300 s"}
    lines = done.stdout.strip().splitlines()
    if lines:
        return json.loads(lines[-1])
    return {"task": task, "implementation": name, "error": done.stderr[-300:]}


# Not recorded: the first import of a library also reads its files from the disk.
first_task = {}
for task in chosen:
    for name in tasks.TASKS[task][1]:
        first_task.setdefault(name, task)
for name, task in first_task.items():
    run(task, name, tempfile.mkdtemp(prefix="numba-", dir=workdir), "0")
print("warm-up done", flush=True)

with output.open("a") as sink:
    for task in chosen:
        names = list(tasks.TASKS[task][1])
        cache = {n: tempfile.mkdtemp(prefix="numba-", dir=workdir) for n in names}
        for stage in ("empty cache", "round 1", "round 2", "round 3"):
            for name in rng.sample(names, len(names)):
                start = time.time()
                row = run(
                    task, name, cache[name], "0" if stage == "empty cache" else "4"
                )
                row.update(
                    stage=stage,
                    load=os.getloadavg()[0],
                    process_s=round(time.time() - start, 3),
                )
                sink.write(json.dumps(row) + "\n")
                sink.flush()
        print(task, "done", flush=True)
