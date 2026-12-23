# SPDX-License-Identifier: AGPL-3.0-only
"""Run the tutorial notebooks and check what their text says about the results."""

import contextlib
import io
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pytest

plt = pytest.importorskip("matplotlib.pyplot")

FOLDER = Path(__file__).resolve().parents[1] / "examples" / "notebooks"
NAMES = sorted(path.stem for path in FOLDER.glob("*.ipynb"))


def read_cells(name):
    notebook = json.loads((FOLDER / f"{name}.ipynb").read_text(encoding="utf-8"))
    return [(cell, "".join(cell["source"])) for cell in notebook["cells"]]


def run(name, monkeypatch):
    """Execute the code cells without Jupyter; compare what they print."""
    monkeypatch.chdir(FOLDER)
    monkeypatch.setattr(plt, "show", lambda: plt.close("all"))
    namespace = {}
    with warnings.catch_warnings(), plt.rc_context():
        for cell, source in read_cells(name):
            if cell["cell_type"] != "code" or source.startswith("%"):
                continue
            printed = io.StringIO()
            with contextlib.redirect_stdout(printed):
                exec(compile(source, f"{name}, cell {cell['id']}", "exec"), namespace)
            stored = "".join(
                "".join(output["text"])
                for output in cell["outputs"]
                if output["output_type"] == "stream"
            )
            assert printed.getvalue() == stored, f"outputs to refresh: {cell['id']}"
    return namespace


def test_three_questions(monkeypatch):
    result = run("three_questions", monkeypatch)
    # "within 2 points", then the readings of the threshold table.
    assert np.abs(result["changes"] - result["true_changes"]).max() <= 2
    low, *_, high = result["rows"]
    assert low["false alarms per 10,000 points"] > 100
    assert high["alarms"] == 3 and high["F1 within 40 points"] == 0


def test_tide_gauge(monkeypatch):
    result = run("tide_gauge", monkeypatch)
    states, residual, storm = (result[k] for k in ("states", "residual", "storm"))
    assert residual[states != storm].std() == pytest.approx(0.10, abs=0.01)
    assert residual[states == storm].std() == pytest.approx(0.55, abs=0.01)
    # The three periods of the text; the sea is below the prediction in the last.
    periods = [
        residual[start:end]
        for start, end in zip(result["starts"], result["ends"], strict=True)
        if states[start] == storm
    ]
    assert len(periods) == 3
    assert periods[0].max() > 3 * periods[1].max() and periods[2].max() < 0
    # Six changes and nine alarms: three alarms match no change.
    assert len(result["changes"]) == 6 and len(result["events"]) == 9
    assert result["score"]["recall"] == 1


@pytest.mark.parametrize("name", NAMES)
def test_notebook_can_be_published(name):
    cells = read_cells(name)
    text = cells[0][1]
    path = f"examples/notebooks/{name}.ipynb"
    assert f"/github/fchavelli/tsseg/blob/main/{path})" in text
    assert f"/gh/fchavelli/tsseg/main?labpath={path.replace('/', '%2F')})" in text
    outputs = json.dumps([cell.get("outputs", []) for cell, _ in cells])
    assert not re.search(r"/(home|tmp|Users)/", outputs), "local path in an output"
    assert '"stderr"' not in outputs and '"error"' not in outputs
