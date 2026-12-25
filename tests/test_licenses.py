# SPDX-License-Identifier: AGPL-3.0-only
"""License notices of the third-party code that tsseg adapts.

aeon is distributed under the BSD 3-Clause License, whose first condition asks
redistributions of source code to retain its copyright notice, conditions and
disclaimer. The detectors adapted from aeon keep a copy of the license in their
directory; ``tsseg/algorithms/base.py``, which sits next to every detector
directory, keeps it in its opening comment.

Some detector modules also copy code from a project other than the one the
detector comes from. The Apache License 2.0 asks redistributions to give a copy
of the license and to keep the attribution notices of the ``NOTICE`` file; the
MIT License asks them to keep the copyright notice and the permission notice.
The ``LICENSE`` file of these detector directories carries them.
"""

from __future__ import annotations

import re
from hashlib import sha256
from pathlib import Path

import pytest

ALGORITHMS = Path(__file__).resolve().parents[1] / "tsseg" / "algorithms"
METRICS_LICENSE = ALGORITHMS.parent / "metrics" / "LICENSE"
AEON_HOLDER = "Copyright (c) The aeon developers."

# Full text of the Apache License 2.0, as shipped with the vendored SNLDS code.
APACHE_COPY = ALGORITHMS / "snlds" / "vendor" / "LICENSE"
FRANCESCHI_NOTICE = (
    "Copyright 2019 Jean-Yves Franceschi, Aymeric Dieuleveut, Martin Jaggi"
)
MIT_PERMISSION = (
    "The above copyright notice and this permission notice shall be included in all"
)

# Detector directories whose module holds code taken from another project:
# the copyright line of the Apache ``NOTICE`` and the MIT copyright lines that
# the ``LICENSE`` of the directory must keep.
BORROWED_CODE = {
    # Causal CNN encoder, Dataset and training loop of Franceschi et al. (2019);
    # Chomp1d and CausalConvolutionBlock partly from locuslab/TCN.
    "time2state": (
        FRANCESCHI_NOTICE,
        ["Copyright (c) 2022 Chengyu Wang", "Copyright (c) 2018 CMU Locus Lab"],
    ),
    # Dataset and training loop of Franceschi et al. (2019); moving_avg and
    # series_decomp from thuml/Autoformer. The license of E2Usd has two holders.
    "e2usd": (
        FRANCESCHI_NOTICE,
        [
            "Copyright (c) 2023-2026 E2Usd contributors\n"
            "Copyright (c) 2022 Chengyu Wang",
            "Copyright (c) 2021 THUML @ Tsinghua University",
        ],
    ),
}

AEON_COPIES = sorted(
    path
    for path in ALGORITHMS.glob("*/LICENSE")
    if AEON_HOLDER in path.read_text(encoding="utf-8")
)


def test_no_component_forbids_commercial_use():
    """The AGPL-3.0-only allows commercial use: so must all bundled code.

    The uGLAD solver bundled up to 0.5.3 did not.
    """
    forbidden = re.compile(r"non-?commercial (licen[cs]e|use only)", re.IGNORECASE)
    files = [
        path
        for path in ALGORITHMS.parent.rglob("*")
        if path.suffix in {".py", ".md", ".txt"} or path.stem in {"LICENSE", "LICENCE"}
    ]
    assert files
    found = [
        str(path.relative_to(ALGORITHMS.parent))
        for path in files
        if forbidden.search(path.read_text(encoding="utf-8", errors="replace"))
    ]
    assert not found, f"terms that exclude commercial use: {found}"


def _license_text(path: Path) -> list[str]:
    """Lines of a license copy, from its title on (the preamble is dropped).

    A ``---`` line ends the copy: a ``LICENSE`` that also carries the license
    of the project aeon adapted its code from puts it after that line.
    """
    text = path.read_text(encoding="utf-8")
    text = text[text.index("BSD 3-Clause License") :].split("\n---\n", 1)[0]
    return text.strip().splitlines()


def _opening_comment(path: Path) -> list[str]:
    """Comment lines that open a module, without their ``#`` prefix."""
    lines = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("#"):
            break
        lines.append(line[2:] if line.startswith("# ") else line[1:])
    return lines


def _contains_block(lines: list[str], block: list[str]) -> bool:
    """Whether ``block`` appears in ``lines`` as consecutive lines."""
    size = len(block)
    return any(
        lines[start : start + size] == block for start in range(len(lines) - size + 1)
    )


def test_aeon_copies_are_found():
    """The detectors adapted from aeon ship a copy of its license."""
    assert {path.parent.name for path in AEON_COPIES} >= {
        "eagglo",
        "ggs",
        "hidalgo",
        "igts",
    }


def test_ggs_keeps_the_notice_of_the_original_code():
    """GGS comes from aeon, which adapted it from cvxgrp/GGS (BSD 2-Clause).

    The ``LICENSE`` of ``ggs/`` keeps both licenses: aeon's first, then the
    BSD 2-Clause License of the original code, after a ``---`` line.
    """
    text = (ALGORITHMS / "ggs" / "LICENSE").read_text(encoding="utf-8")
    aeon, original = text.split("\n---\n", 1)
    assert AEON_HOLDER in aeon
    assert "BSD 2-Clause License" in original
    assert "Copyright (c) 2018, Stanford University Convex Optimization Group" in (
        original
    )
    assert "Redistributions of source code must retain" in original


@pytest.mark.parametrize("copy", AEON_COPIES, ids=lambda path: path.parent.name)
def test_base_module_keeps_the_aeon_notice(copy):
    """``base.py`` opens with aeon's license, word for word as in each copy."""
    header = _opening_comment(ALGORITHMS / "base.py")
    assert _contains_block(header, _license_text(copy))


def _lines(text: str) -> list[str]:
    """Lines of ``text`` without trailing whitespace."""
    return [line.rstrip() for line in text.splitlines()]


def _borrowed_license(directory: str) -> str:
    path = ALGORITHMS / directory / "LICENSE"
    assert path.is_file(), f"{directory}/ has no LICENSE file"
    return path.read_text(encoding="utf-8")


@pytest.mark.parametrize("directory", sorted(BORROWED_CODE))
def test_borrowed_apache_code_ships_the_license(directory):
    """The full Apache License 2.0 text is in the directory's ``LICENSE``."""
    apache = _lines(APACHE_COPY.read_text(encoding="utf-8").strip("\n"))
    assert _contains_block(_lines(_borrowed_license(directory)), apache)


@pytest.mark.parametrize("directory", sorted(BORROWED_CODE))
def test_borrowed_apache_code_keeps_the_notice(directory):
    """The attribution of the upstream ``NOTICE`` file is kept."""
    notice, _ = BORROWED_CODE[directory]
    assert notice in _borrowed_license(directory)


@pytest.mark.parametrize("directory", sorted(BORROWED_CODE))
def test_borrowed_mit_code_keeps_its_notices(directory):
    """Each MIT copyright line comes with its own permission notice."""
    _, holders = BORROWED_CODE[directory]
    text = _borrowed_license(directory)
    for holder in holders:
        assert holder in text
        assert MIT_PERMISSION in text.split(holder, 1)[1]
    assert text.count(MIT_PERMISSION) == len(holders)


@pytest.mark.parametrize(
    ("upstream", "digest"),
    [
        (
            "scikit-learn",
            "38fe3cfecdd5a52d3e01984d21492e38566139f982b516b824508e41a7c4d24b",
        ),
        ("TSSB", "f4da909e6c1eade83bba59138bdf6b52c5fab3ebc48ee029b66f1900a26e16f4"),
        (
            "TCPDBench",
            "0a35df042bf51e870fb8eeb415bd1ccff3bdc04b92e26df49f66a61a96588496",
        ),
    ],
    ids=["scikit-learn", "TSSB", "TCPDBench"],
)
def test_metrics_keep_complete_upstream_notices(upstream, digest):
    """Keep the complete pinned texts while allowing whitespace cleanup."""
    assert METRICS_LICENSE.is_file(), "metrics/LICENSE is missing"
    sections = METRICS_LICENSE.read_text(encoding="utf-8").split("\n---\n")[1:]
    for section in sections:
        lines = [" ".join(line.split()) for line in section.strip().splitlines()]
        if sha256("\n".join(lines).encode("utf-8")).hexdigest() == digest:
            return
    pytest.fail(f"metrics/LICENSE does not retain the full {upstream} notice")
