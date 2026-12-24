# SPDX-License-Identifier: AGPL-3.0-only
"""Points per second of the online detectors. Usage: online.py OUTPUT.jsonl CPU SECONDS

Default settings, one and three channels. The stream arrives one point per call, or
in blocks of 100 points. The first 2,000 points (calibration, compilation) are left out.
"""

import inspect
import json
import subprocess
import sys
import time
import warnings

import tasks

from tsseg import algorithms
from tsseg.algorithms.base_online import BaseOnlineSegmenter

WARM_UP = 2000


def measure(name, channels, block, budget):
    """Stream points for ``budget`` seconds of CPU time, in this process."""
    X = tasks.mean_shifts(100_000, channels, 21, changes=49)
    row = {"detector": name, "d": channels, "block": block}
    try:
        model = getattr(algorithms, name)()
        start = time.process_time()
        for i in range(0, WARM_UP, block):
            model.update(X[i : i + block])
        row["first_2000_points_cpu_s"] = round(time.process_time() - start, 3)
        count, start = 0, time.process_time()
        for i in range(WARM_UP, len(X), block):
            model.update(X[i : i + block])
            count += block
            if time.process_time() - start > budget:
                break
        elapsed = time.process_time() - start
        row.update(points=count, points_per_cpu_s=round(count / elapsed, 1))
    except Exception as error:
        row["error"] = f"{type(error).__name__}: {error}"[:200]
    return row


def main(output, cpu, budget):
    """One new process per detector, number of channels and block size."""
    names = [
        name
        for name, member in inspect.getmembers(algorithms, inspect.isclass)
        if name in algorithms.__all__ and issubclass(member, BaseOnlineSegmenter)
    ]
    with open(output, "w") as sink:
        for name in names:
            for channels, block in ((1, 1), (1, 100), (3, 1), (3, 100)):
                cell = [name, str(channels), str(block), budget]
                command = ["taskset", "-c", cpu, sys.executable, __file__, *cell]
                done = subprocess.run(command, capture_output=True, text=True)
                sink.write(done.stdout.strip().splitlines()[-1] + "\n")
                print(done.stdout.strip(), flush=True)


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    if len(sys.argv) == 4:
        main(*sys.argv[1:])
    else:
        name, channels, block, budget = sys.argv[1:]
        print(json.dumps(measure(name, int(channels), int(block), float(budget))))
