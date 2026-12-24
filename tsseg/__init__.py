# SPDX-License-Identifier: AGPL-3.0-only
"""
tsseg: A Python library for time series segmentation, compatible with aeon.

``import tsseg`` stays light: the detectors of :mod:`tsseg.algorithms` are
imported on first access to ``tsseg.algorithms``.
"""

from typing import Any as _Any

from ._catalog import list_detectors
from .data.datasets import load_mocap

__version__ = "0.6.0.dev1"

__all__ = ["list_detectors", "load_mocap"]

#: Subpackages imported on first attribute access.
_LAZY_SUBMODULES = ("algorithms",)


def __getattr__(name: str) -> _Any:
    if name in _LAZY_SUBMODULES:
        import importlib

        # Importing the subpackage also binds it as an attribute of tsseg.
        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
