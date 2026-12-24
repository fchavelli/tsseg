# SPDX-License-Identifier: AGPL-3.0-only
"""``tsseg.list_detectors``: the packaged records, the filters, the imports."""

from __future__ import annotations

import doctest
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest
from catalog_snapshot import PATH, snapshot

import tsseg
import tsseg._catalog as catalog
from tsseg import list_detectors
from tsseg.algorithms._dependencies import EXTRAS, missing_dependencies


def _names(**filters):
    return [record["name"] for record in list_detectors(**filters)]


def test_records_match_the_classes():
    packaged = json.loads(PATH.read_text(encoding="utf-8"))
    assert packaged == snapshot(), "tsseg/_catalog.json is stale: run make catalog"


def test_readme_lists_every_detector():
    root = Path(__file__).resolve().parents[1]
    if not (root / "docs/detectors").is_dir():
        pytest.skip("needs a Git checkout")
    readme = (root / "README.md").read_text(encoding="utf-8")
    section = readme.split("\n## Detectors\n")[1].split("\n## ")[0]
    blocks = re.split(r"\*\*[^*]+ \((\d+)\)\*\*", section)[1:]
    offline = dict(online=False, detector_type="change_point_detection")
    groups = [offline, {"online": True}, {"detector_type": "state_detection"}]
    for total, block, filters in zip(blocks[::2], blocks[1::2], groups, strict=True):
        pages = set(re.findall(r"detectors/(\w+)\.html", block)) - {"random"}
        names = {
            name
            for page in pages
            for name in re.findall(
                r"\w+Detector\b",
                (root / f"docs/detectors/{page}.rst").read_text("utf-8"),
            )
        }
        expected = set(_names(**filters)) - {"RandomDetector"}
        assert len(pages) == int(total) == len(expected)
        assert expected <= names


def test_records_have_the_documented_keys():
    for record in list_detectors():
        assert set(record) == set(catalog.DetectorInfo.__annotations__)
        assert record["univariate"] or record["multivariate"]
        assert record["unsupervised"] or record["guided"], record["name"]
        assert record["guided"] == bool(record["guided_by"]), record["name"]
        assert record["online"] == (record["online_memory"] is not None)


def test_neither_detectors_nor_optional_libraries_are_imported():
    optional = sorted(set().union(*EXTRAS.values()))
    code = (
        "import sys; from tsseg import list_detectors\n"
        "assert list_detectors(available=True)\n"
        f"loaded = sys.modules.keys() & {{'tsseg.algorithms', *{optional}}}\n"
        "assert not loaded, loaded\n"
    )
    root = Path(tsseg.__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=root, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_filters_combine():
    assert _names() == sorted(_names(), key=str.casefold)
    assert len(_names()) == len(tsseg.algorithms.__all__)
    states = _names(detector_type="state_detection")
    assert "TiccDetector" in states and "PeltDetector" not in states
    assert "DynpDetector" in _names(unsupervised=False, guided=True, online=False)
    assert "PeltDetector" in _names(guided=False)
    assert _names(online=True, detector_type="state_detection") == []
    both = set(_names(online=True)) & set(_names(multivariate=True))
    assert _names(online=True, multivariate=True) == sorted(both, key=str.casefold)


def test_unknown_detector_type_is_rejected():
    with pytest.raises(ValueError, match="'cpd'"):
        list_detectors(detector_type="cpd")


def test_availability_agrees_with_the_constructors():
    for record in list_detectors():
        missing = missing_dependencies(record["dependencies"])
        assert record["available"] == (not missing), record["name"]


def test_availability_is_looked_up_at_each_call(monkeypatch):
    monkeypatch.setattr(catalog, "find_spec", lambda module: object())
    assert _names(available=False) == []
    monkeypatch.setattr(
        catalog, "find_spec", lambda module: None if module == "torch" else object()
    )
    unavailable = list_detectors(available=False)
    assert "TireDetector" in [record["name"] for record in unavailable]
    assert all(record["extras"] == ["torch"] for record in unavailable)


def test_records_are_independent_copies():
    list_detectors()[0]["guided_by"].append("changed")
    assert "changed" not in list_detectors()[0]["guided_by"]


def test_counts_of_the_prior_work_page():
    page = Path(__file__).parents[1] / "docs" / "prior_work.rst"
    result = doctest.testfile(str(page), module_relative=False)
    assert result.attempted
    assert result.failed == 0, "update the counts of docs/prior_work.rst"
