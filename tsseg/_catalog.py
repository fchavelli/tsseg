# SPDX-License-Identifier: AGPL-3.0-only
"""List the public detectors and what they accept, without importing them.

Importing ``tsseg.algorithms`` loads SciPy, scikit-learn and, when they are
installed, optional libraries such as Numba. The catalog reads
``_catalog.json`` instead: one record per detector, taken from its tags and
constructor by ``tests/catalog_snapshot.py`` (``make catalog``).
``tests/test_catalog.py`` compares the file with the classes.
"""

from __future__ import annotations

import json
from importlib.resources import files
from importlib.util import find_spec
from typing import Literal, TypedDict

__all__ = ["DetectorInfo", "list_detectors"]

_DETECTOR_TYPES = ("change_point_detection", "state_detection")


class DetectorInfo(TypedDict):
    """Record of one detector, see :func:`tsseg.list_detectors`."""

    name: str
    detector_type: str
    online: bool
    online_memory: str | None
    univariate: bool
    multivariate: bool
    non_guided: bool
    guided: bool
    guided_by: list[str]
    dependencies: list[str]
    extras: list[str]
    available: bool


def _is_installed(module: str) -> bool:
    """Look ``module`` up without importing it."""
    try:
        return find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def list_detectors(
    *,
    detector_type: Literal["change_point_detection", "state_detection"] | None = None,
    online: bool | None = None,
    univariate: bool | None = None,
    multivariate: bool | None = None,
    non_guided: bool | None = None,
    guided: bool | None = None,
    available: bool | None = None,
) -> list[DetectorInfo]:
    """List the detectors of :mod:`tsseg.algorithms` and what each one accepts.

    No detector is imported, nor any optional dependency. A detector must match
    every filter given; ``None`` accepts any value.

    Parameters
    ----------
    detector_type : {"change_point_detection", "state_detection"}, optional
        What ``predict`` returns: change points or one state per time point.
    online : bool, optional
        Whether the detector reads a stream with ``update``.
    univariate : bool, optional
        Whether it accepts series with one channel.
    multivariate : bool, optional
        Whether it accepts series with several channels.
    non_guided : bool, optional
        Whether it runs without the number of change points or states.
    guided : bool, optional
        Whether it can take this number.
    available : bool, optional
        Whether the optional modules it needs are installed.

    Returns
    -------
    list of dict
        One record per detector, sorted by name, that ``json.dumps`` accepts.
        Its keys are the filters above and:

        * ``name``: class name in :mod:`tsseg.algorithms`;
        * ``online_memory``: how the state of an online detector grows,
          ``"constant"``, ``"window"`` or ``"growing"`` (``None`` offline);
        * ``guided_by``: constructor parameters that take the number of change
          points or states (``max_cps``, ``k_max`` and ``n_max_states`` are upper
          bounds);
        * ``dependencies``: optional modules the detector imports;
        * ``extras``: extras of tsseg that install them.

    Examples
    --------
    >>> from tsseg import list_detectors
    >>> [d["name"] for d in list_detectors(non_guided=False, multivariate=True)]
    ['DynpDetector', 'EspressoDetector', 'HidalgoDetector', 'InformationGainDetector', 'SNLDSDetector', 'SSTDetector']
    >>> dynp = list_detectors(non_guided=False)[0]
    >>> dynp["guided_by"], dynp["extras"]
    (['n_cps'], [])
    """
    if detector_type is not None and detector_type not in _DETECTOR_TYPES:
        raise ValueError(
            f"detector_type must be one of {_DETECTOR_TYPES}, got {detector_type!r}"
        )
    filters = {
        "detector_type": detector_type,
        "online": online,
        "univariate": univariate,
        "multivariate": multivariate,
        "non_guided": non_guided,
        "guided": guided,
        "available": available,
    }
    wanted = {key: value for key, value in filters.items() if value is not None}
    text = files("tsseg").joinpath("_catalog.json").read_text(encoding="utf-8")
    records = json.loads(text)
    for record in records:
        record["available"] = all(map(_is_installed, record["dependencies"]))
    return [
        record
        for record in records
        if all(record[key] == value for key, value in wanted.items())
    ]
