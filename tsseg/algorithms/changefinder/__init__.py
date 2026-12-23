# SPDX-License-Identifier: AGPL-3.0-only
"""ChangeFinder change-point detection algorithm (batch and online)."""

from .detector import ChangeFinderDetector
from .online import ChangeFinderOnlineDetector

__all__ = ["ChangeFinderDetector", "ChangeFinderOnlineDetector"]
