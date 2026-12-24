# SPDX-License-Identifier: AGPL-3.0-only
"""Every public detector passes ``tsseg.testing.check_segmenter``.

The check is the one offered to authors of other detectors. ``test_common.py``
tests the contract point by point, on one series; this one also predicts a
second series of another length and, for online detectors, replays a stream in
chunks and resumes it from a pickled checkpoint.
"""

import warnings

import numpy as np

from tsseg.testing import check_segmenter

from .conftest import apply_supervision

# These detectors need twice their default window of 256 points.
_MIN_LENGTH = {"Time2StateDetector": 600, "E2USDDetector": 600}
# Shorter training or sampling: the contract does not depend on its length.
_SHORTER = {
    "Time2StateDetector": {"nb_steps": 2, "depth": 2},
    "E2USDDetector": {"nb_steps": 2},
    "HidalgoDetector": {"n_iter": 20, "sampling_rate": 1},
}


def _series(n_timepoints, n_channels):
    """Three segments, the second one shifted; the channels are not collinear."""
    rng = np.random.default_rng(8)
    y = np.repeat([0, 1, 0], [n_timepoints * k // 280 for k in (100, 80, 100)])
    signs = np.array([3.0, -3.0])[:n_channels]
    return y[:, None] * signs + rng.normal(scale=0.3, size=(len(y), n_channels)), y


def test_check_segmenter(algorithm):
    name, _cls, override, instance = algorithm
    instance.set_params(**_SHORTER.get(name, {}))
    n_channels = 2 if instance.get_tag("capability:multivariate") else 1
    X, y = _series(_MIN_LENGTH.get(name, 280), n_channels)
    if override.semi_supervised:
        apply_supervision(instance, y)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        check_segmenter(instance, X, y, X_predict=X[10:-7])
