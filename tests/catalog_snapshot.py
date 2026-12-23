# SPDX-License-Identifier: AGPL-3.0-only
"""Write ``tsseg/_catalog.json``, the data of ``tsseg.list_detectors``.

Run ``make catalog`` after a change to the public detectors, their tags or the
parameters that guide them. ``test_catalog.py`` fails until then.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import tsseg.algorithms as algorithms
from tsseg.algorithms._dependencies import _extras_for
from tsseg.algorithms.utils import SUPERVISION_PARAMS

PATH = Path(__file__).resolve().parents[1] / "tsseg" / "_catalog.json"


def record(name: str) -> dict:
    """What the class says of itself, through its tags and its constructor."""
    cls = getattr(algorithms, name)
    tags = cls.get_class_tags()
    guided = tags["capability:semi_supervised"]
    parameters = inspect.signature(cls.__init__).parameters
    dependencies = tags["python_dependencies"] or []
    extras, left_over = _extras_for(dependencies, set(dependencies))
    assert not left_over, f"{name}: no extra installs {left_over}"
    return {
        "name": name,
        "detector_type": tags["detector_type"],
        "online": tags["capability:online"],
        "online_memory": tags.get("online:memory"),
        "univariate": tags["capability:univariate"],
        "multivariate": tags["capability:multivariate"],
        "unsupervised": tags["capability:unsupervised"],
        "guided": guided,
        "guided_by": [p for p in parameters if p in SUPERVISION_PARAMS and guided],
        "dependencies": dependencies,
        "extras": extras,
    }


def snapshot() -> list[dict]:
    return [record(name) for name in sorted(algorithms.__all__, key=str.casefold)]


if __name__ == "__main__":
    PATH.write_text(json.dumps(snapshot(), indent=1) + "\n", encoding="utf-8")
