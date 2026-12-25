# SPDX-License-Identifier: AGPL-3.0-only
"""Seeded draws from NumPy's global generator that leave the caller's untouched."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np

__all__ = ["numpy_state"]


@contextmanager
def numpy_state(seed: int | tuple[Any, ...] | dict[str, Any] | None) -> Iterator[None]:
    """Seed ``numpy.random`` inside the block, then restore its former state.

    For code that can only draw from the global generator. New code should use
    a local ``numpy.random.default_rng``.

    Parameters
    ----------
    seed : int, state or None
        A seed, or a state returned by ``numpy.random.get_state``. ``None``
        changes nothing: the block draws from the caller's generator.
    """
    if seed is None:
        yield
        return
    caller = np.random.get_state()
    try:
        if isinstance(seed, (tuple, dict)):
            np.random.set_state(seed)
        else:
            np.random.seed(seed)
        yield
    finally:
        np.random.set_state(caller)
