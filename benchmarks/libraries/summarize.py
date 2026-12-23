# SPDX-License-Identifier: AGPL-3.0-only
"""Summarise the measurements. Usage: summarize.py RESULTS_DIRECTORY

Reads ``timings.jsonl`` and ``online.jsonl``. Writes ``summary.csv`` (one row per
library and task) and the two tables of the documentation page.

Times are CPU times. ``first_use_s`` is the import and the first call with an empty
Numba cache. The other times are medians over three new processes.
"""

import collections
import csv
import json
import statistics
import sys
from pathlib import Path

LABELS = {
    "pelt-l2-d1": "PELT, L2",
    "pelt-l2-d3": "PELT, L2",
    "pelt-rbf-d3": "PELT, RBF",
    "dynp-l2-d3": "DynP, L2",
    "binseg-l2-d1": "BinSeg, L2",
    "bottomup-l2-d3": "BottomUp, L2",
    "window-l2-d3": "Window, L2",
    "clasp": "ClaSP",
    "clap": "CLaP",
    "fluss": "FLUSS",
    "eagglo": "E-Agglo",
    "ggs": "GGS",
    "igts": "IGTS",
    "changeforest": "changeforest",
    "class-stream": "ClaSS (online)",
}


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def summarise(group):
    fresh = [r for r in group if r["stage"] == "empty cache"][0]
    sessions = [r for r in group if r["stage"] != "empty cache"]
    later = [t for r in sessions for t in r["cpu_s"]]
    ratios = [
        statistics.median(w / c for w, c in zip(r["wall_s"], r["cpu_s"], strict=True))
        for r in sessions
    ]
    calls = [statistics.median(r["cpu_s"]) for r in sessions]
    return {
        "points": fresh["n"],
        "channels": fresh["d"],
        "first_use_s": round(fresh["import_s"] + fresh["first_cpu_s"], 2),
        "import_s": round(statistics.median(r["import_s"] for r in sessions), 2),
        "first_call_ms": round(
            1e3 * statistics.median(r["first_cpu_s"] for r in sessions), 2
        ),
        "next_calls_ms": round(1e3 * statistics.median(calls), 3),
        "min_ms": round(1e3 * min(later), 3),
        "max_ms": round(1e3 * max(later), 3),
        "wall_over_cpu": round(statistics.median(ratios), 2),
        "peak_mib": statistics.median(r["peak_mib"] for r in sessions),
    }


def duration(ms):
    """Two significant digits: 1.2 ms, 55 ms, 2.3 s."""
    value, unit = (ms / 1e3, "s") if ms >= 995 else (ms, "ms")
    return f"{float(f'{value:.2g}'):g} {unit}"


def write(path, rows):
    with path.open("w", newline="") as sink:
        csv.writer(sink, lineterminator="\n").writerows(rows)


def main(directory):
    cells, outputs = collections.OrderedDict(), collections.defaultdict(set)
    for row in read(directory / "timings.jsonl"):
        cells.setdefault(row["task"], collections.OrderedDict())
        cells[row["task"]].setdefault(row["implementation"], []).append(row)
        outputs[row["task"]].add(tuple(row["output"]))

    summary, page = [], [["Task", "Points × channels", "tsseg", "Other libraries"]]
    for task, group in cells.items():
        done = {name: summarise(rows) for name, rows in group.items()}
        same = len(outputs[task]) == 1
        summary += [[task, name, same, *cell.values()] for name, cell in done.items()]
        ours = done["tsseg"]
        others = sorted(name for name in done if not name.startswith("tsseg"))
        page.append(
            [
                LABELS[task],
                f"{ours['points']:,} × {ours['channels']}",
                duration(ours["next_calls_ms"]),
                ", ".join(f"{n} {duration(done[n]['next_calls_ms'])}" for n in others),
            ]
        )
    header = ["task", "implementation", "same_change_points", *ours]
    write(directory / "summary.csv", [header, *summary])
    write(directory / "table.csv", page)

    speed = collections.OrderedDict()
    for row in read(directory / "online.jsonl"):
        rate = row.get("points_per_cpu_s")
        cell = f"{float(f'{rate:.2g}'):,.0f}" if rate else "–"
        speed.setdefault(row["detector"], []).append(cell)
    header = ["Detector", "1 channel, one by one", "1 channel, by 100"]
    header += ["3 channels, one by one", "3 channels, by 100"]
    write(directory / "online.csv", [header, *([k, *v] for k, v in speed.items())])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
