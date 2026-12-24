# SPDX-License-Identifier: AGPL-3.0-only AND BSD-2-Clause
"""Custom exceptions used by the vendored ruptures components."""


class NotEnoughPoints(Exception):
    """Raised when a segment is too short for a cost evaluation."""


class BadSegmentationParameters(Exception):
    """Raised when segmentation parameters admit no feasible solution."""
