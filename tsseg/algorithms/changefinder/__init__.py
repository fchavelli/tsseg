"""ChangeFinder change-point detection algorithm (batch and online)."""

from .detector import ChangeFinderDetector
from .online import ChangeFinderOnlineDetector

__all__ = ["ChangeFinderDetector", "ChangeFinderOnlineDetector"]
