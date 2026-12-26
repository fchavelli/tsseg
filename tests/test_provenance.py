# SPDX-License-Identifier: AGPL-3.0-only
"""Every file says under which license it is distributed.

Each Python file starts with an SPDX line. In a directory that adapts code
published elsewhere, the line also names the license of that code. A new
directory, a license that the AGPL cannot include, or a copyright notice in a
file that declares no third-party code makes these tests fail.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
OWN = "AGPL-3.0-only"
HEADER = "# SPDX-License-Identifier: "

# Code adapted from other projects: a directory, or a single file.
THIRD_PARTY = {
    "tsseg/algorithms/bagel": "GPL-2.0-or-later",
    "tsseg/algorithms/base.py": "BSD-3-Clause",
    "tsseg/algorithms/bocd": "MIT",
    "tsseg/algorithms/bocpdms": "MIT",
    "tsseg/algorithms/clap": "BSD-3-Clause",
    "tsseg/algorithms/class_streaming": "BSD-3-Clause",
    "tsseg/algorithms/e2usd": "Apache-2.0 AND MIT",
    "tsseg/algorithms/eagglo": "BSD-3-Clause",
    "tsseg/algorithms/focus": "GPL-3.0-or-later",
    "tsseg/algorithms/ggs": "BSD-2-Clause AND BSD-3-Clause",
    "tsseg/algorithms/gridcp": "MIT",
    "tsseg/algorithms/hidalgo": "BSD-3-Clause",
    "tsseg/algorithms/icid": "GPL-3.0-only",
    "tsseg/algorithms/igts": "BSD-3-Clause",
    "tsseg/algorithms/klcpd": "BSD-3-Clause",
    "tsseg/algorithms/laplacian": "BSD-3-Clause AND ISC",
    "tsseg/algorithms/mosum": "GPL-3.0-or-later",
    "tsseg/algorithms/ocd": "GPL-3.0-only",
    "tsseg/algorithms/rulsif": "MIT",
    "tsseg/algorithms/ruptures": "BSD-2-Clause",
    "tsseg/algorithms/snlds/vendor": "Apache-2.0",
    "tsseg/algorithms/ticc": "BSD-2-Clause",
    "tsseg/algorithms/time2state": "Apache-2.0 AND MIT",
    "tsseg/metrics/change_point_detection.py": "BSD-3-Clause AND MIT",
    "tsseg/metrics/state_detection.py": "BSD-3-Clause",
}

# Their authors publish no license and have been asked for one. Do not add to
# this list: code without a license cannot be distributed. Once a permission is
# received, move the directory to PERMITTED, or to THIRD_PARTY if the authors
# chose a license.
UNLICENSED = {
    "tsseg/algorithms/autoplait",
    "tsseg/algorithms/espresso",
    "tsseg/algorithms/tscp2",
}

# Code without a public license, distributed under the license of tsseg with the
# permission of its authors. The LICENSE file of the directory says so.
PERMITTED = {"tsseg/algorithms/tire"}

SOURCES = ("tsseg/*.py", "tests/*.py", "docs/*.py", "examples/*.py", "benchmarks/*.py")

# Data tables, with the file that gives their source and terms.
DATA = {
    "tsseg/data/mocap": "tsseg/data/mocap/NOTICE.txt",
    "examples/gallery/data": "examples/gallery/data/README.md",
    "docs/examples/_figures": "examples/gallery/data/README.md",
    "benchmarks/libraries/results": "benchmarks/libraries/README.md",
}

# Licenses whose code a program under the AGPL-3.0 can include.
COMPATIBLE = {
    "Apache-2.0",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "GPL-2.0-or-later",
    "GPL-3.0-only",
    "GPL-3.0-or-later",
    "ISC",
    "MIT",
}


def _tracked(*patterns: str) -> list[str]:
    try:
        listing = subprocess.run(
            ["git", "-C", str(ROOT), "ls-files", "-z", *patterns],
            capture_output=True,
            check=True,
            encoding="utf-8",
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("needs a Git checkout")
    # A file deleted but not committed yet is still listed.
    return [name for name in listing.split("\0") if name and (ROOT / name).is_file()]


def _owner(name: str, places) -> str | None:
    """The entry of ``places`` that is ``name`` or a directory above it."""
    parents = [name, *(str(parent) for parent in Path(name).parents)]
    return next((parent for parent in parents if parent in places), None)


def _text(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def expected_header(name: str) -> str | None:
    """The SPDX line of a file; ``None`` for code without a license."""
    if _owner(name, UNLICENSED):
        return None
    source = _owner(name, THIRD_PARTY)
    return HEADER + (f"{OWN} AND {THIRD_PARTY[source]}" if source else OWN)


def test_every_source_file_names_its_license():
    wrong = {}
    for name in _tracked(*SOURCES):
        expected = expected_header(name)
        opening = _text(name).splitlines()[:3]
        found = [line for line in opening if line.startswith(HEADER)]
        # The files of Google Research keep their own notice, unchanged.
        if name.startswith("tsseg/algorithms/snlds/vendor/") and not found:
            if "Licensed under the Apache License, Version 2.0" in _text(name):
                continue
        if found != ([expected] if expected else []):
            wrong[name] = expected or "no SPDX line: this code has no license"
    assert not wrong, "expected first lines:\n" + "\n".join(
        f"{name}: {line}" for name, line in wrong.items()
    )


def test_third_party_licenses_are_compatible_and_shipped():
    for place, expression in THIRD_PARTY.items():
        assert set(expression.split(" AND ")) <= COMPATIBLE, place
        if place != "tsseg/algorithms/base.py":  # its opening comment is the license
            directory = ROOT / place if (ROOT / place).is_dir() else ROOT / place / ".."
            assert (directory.resolve() / "LICENSE").is_file(), place


def test_permissions_are_stated():
    for place in PERMITTED:
        assert "with the\npermission of" in _text(f"{place}/LICENSE"), place


def test_borrowed_code_is_declared():
    notice = re.compile(
        r"\bcopyright \(c\)|\b(adapted|copied|ported|taken|vendored) from:? *<?https?:",
        re.IGNORECASE,
    )
    undeclared = [
        name
        for name in _tracked("tsseg/*.py")
        if not _owner(name, THIRD_PARTY)
        and not _owner(name, UNLICENSED | PERMITTED)
        and notice.search(_text(name))
    ]
    assert not undeclared, "add these files, or their directory, to THIRD_PARTY"


def test_readme_lists_the_same_components():
    table = _text("README.md").split("<summary>Components, licenses and sources")[1]
    rows = [row.split("|")[1:4] for row in table.splitlines() if row.startswith("| `")]
    without_license = {
        f"tsseg/algorithms/{component.split('`')[1].strip('/')}"
        for component, license_, _ in rows
        if "not specified" in license_
    }
    assert without_license == UNLICENSED
    by_permission = {
        f"tsseg/algorithms/{component.split('`')[1].strip('/')}"
        for component, license_, _ in rows
        if "by permission" in license_
    }
    assert by_permission == PERMITTED
    listed = " ".join(component for component, _, _ in rows).lower()
    for place in THIRD_PARTY:
        directory = Path(place).parent if place.endswith(".py") else Path(place)
        name = "base" if place.endswith("base.py") else directory.name
        assert (name if name != "vendor" else "snlds/vendor") in listed, place


def test_data_files_have_a_source():
    for directory, source in DATA.items():
        if (ROOT / directory).is_dir():
            assert (ROOT / source).is_file(), directory
    tables = [
        name for kind in ("csv", "npy", "npz", "mat") for name in _tracked(f"*.{kind}")
    ]
    assert tables
    unknown = [name for name in tables if not _owner(name, DATA)]
    assert not unknown, "give the source and terms of these files in DATA"


def test_package_holds_no_unknown_kind_of_file():
    """No binary, model weights or foreign source slips into the package."""
    kinds = {".py", ".md"}
    known = {"tsseg/_catalog.json", "tsseg/py.typed", "tsseg/data/mocap/NOTICE.txt"}
    unknown = [
        name
        for name in _tracked("tsseg")
        if Path(name).suffix not in kinds
        and Path(name).name != "LICENSE"
        and name not in known
        and not _owner(name, DATA)
    ]
    assert not unknown
