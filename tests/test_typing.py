# SPDX-License-Identifier: AGPL-3.0-only
"""The core modules and typical user code pass mypy.

tsseg ships ``py.typed`` (PEP 561), so type checkers read its annotations in
user code. The modules checked and the options are in ``[tool.mypy]`` of
``pyproject.toml``; ``make typecheck`` runs the same command.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

if not (ROOT / "pyproject.toml").is_file():
    pytest.skip("not a source checkout", allow_module_level=True)


@pytest.mark.slow
def test_core_modules_and_user_code_pass_mypy(tmp_path):
    pytest.importorskip("mypy")
    result = subprocess.run(
        [sys.executable, "-m", "mypy", "--cache-dir", str(tmp_path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
