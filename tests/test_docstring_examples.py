# SPDX-License-Identifier: AGPL-3.0-only
"""The examples of the docstrings run and print what they announce."""

import doctest
import importlib
from pathlib import Path

import pytest

import tsseg

PACKAGE = Path(tsseg.__file__).parent
MODULES = [
    ".".join(("tsseg", *path.relative_to(PACKAGE).with_suffix("").parts))
    for path in sorted(PACKAGE.rglob("*.py"))
    if ">>> " in path.read_text(encoding="utf-8")
]


@pytest.mark.parametrize("name", MODULES)
def test_examples(name):
    try:
        module = importlib.import_module(name)
    except ImportError as error:  # an optional dependency is missing
        pytest.skip(str(error))
    try:
        for example in doctest.DocTestFinder().find(module):
            doctest.DebugRunner(verbose=False).run(example)
    except doctest.UnexpectedException as error:
        _, exception, _ = error.exc_info
        if isinstance(exception, ImportError):
            pytest.skip(str(exception))
        raise exception from None
    except doctest.DocTestFailure as error:
        pytest.fail(
            f"{error.example.source}expected {error.example.want}got {error.got}"
        )
