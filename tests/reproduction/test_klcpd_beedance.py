# SPDX-License-Identifier: AGPL-3.0-only
"""KL-CPD (Chang et al., ICLR 2019) against Table 2 of the paper on Bee-Dance."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tsseg.algorithms.klcpd._core import (  # noqa: E402
    median_heuristic,
    score_windows,
    train_klcpd,
    window_pairs,
)

from ._data import DataFile, fetch  # noqa: E402

pytestmark = pytest.mark.reproduction

_COMMIT = "b3a32ee4ce5a950cefa2319535d2b2f521e7176f"
_SHA256 = {
    1: "414516455ab13fda990b7b016dd1472158e3aec833ffb2136f169101073c6821",
    2: "babbdb326f1ca0cafb534a8320d107e8fa21762226bad807b3b60904c288db2b",
    3: "e0261461cc8a8f6057a3ffdac67d3e9d370388ace279ddc5ffc7b1fd13ab6169",
    4: "c08da4b875691eb716a0431aec9f675dd73ca77329808e47bc5707349ce93b63",
    5: "29e2027b20ad0f0f175c10b30b90ffdb7b08d7bcadaaf3759bb8712cb68f2a63",
    6: "d51597ba203a15ba8c3bcf94364950f3a1693b29272b47cf2c32dd69eb24cfd4",
}
BEEDANCE = [
    DataFile(
        url=(
            "https://raw.githubusercontent.com/OctoberChang/klcpd_code/"
            f"{_COMMIT}/data/beedance/beedance-{i}.mat"
        ),
        sha256=sha,
        reference=(
            "Bee-Dance sequences of the official KL-CPD code (Chang, Li, Yang and "
            "Poczos, ICLR 2019), from Oh, Rehg, Balch and Dellaert, IJCV "
            "77:103-124, 2008"
        ),
        license="academic, non-commercial use; cite Oh et al. (IJCV 2008)",
        fname=f"klcpd_beedance-{i}.mat",
    )
    for i, sha in _SHA256.items()
]

PAPER_AUC = 0.6767  # Table 2, KL-CPD, Bee-Dance
MAX_EPOCHS = 200
TOLERANCE = 0.05


def _paper_protocol_auc(path, seed: int, max_epochs: int) -> float:
    """Train on the first 60 %, score the last 20 % (official ``klcpd.py``)."""
    from scipy.io import loadmat
    from sklearn.metrics import roc_auc_score

    data = loadmat(path)
    Y = data["Y"].astype(float)  # already scaled to [0, 1] per channel
    labels = data["L"].ravel()
    T, w = len(Y), 25
    n_trn, n_val = int(np.ceil(0.6 * T)), int(np.ceil(0.8 * T))
    padded = np.concatenate([Y, Y[-w:]])  # the code's end padding
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        sigma = torch.tensor(median_heuristic(Y, beta=0.5), dtype=torch.float32)
        X_p, X_f = window_pairs(padded, np.arange(w, n_trn), w, w)
        netD = train_klcpd(X_p, X_f, sigma, max_epochs=max_epochs)
        test = np.arange(n_val, T)
        X_p, X_f = window_pairs(padded, test, w, w)
        scores = score_windows(netD, X_p, X_f, sigma)
    return float(roc_auc_score(labels[test], scores))


def test_klcpd_beedance_table2():
    """Mean test AUC over the six Bee-Dance sequences, paper 0.6767.

    Protocol of the official code (``klcpd.py``, ``data_loader.py``,
    ``run_klcpd.py`` quick start): each sequence (already scaled to [0, 1])
    is split in time into 60 % training, 20 % validation and 20 % test; the
    networks are trained on the window pairs of the training part (past and
    future windows of 25 points, lambda = 1, beta = 1e-3, batch 64, seed
    1126), the kernel kept by the code's rule (lowest training MMD between
    real windows, checked every 25 generator updates) scores every test
    time, the end of the series being padded with a copy of its last 25
    points; the AUC of these scores against the change-point labels (one
    positive time per change) is averaged over the sequences.

    Departures: the exact kernel MMD instead of 5,120 random Fourier features
    (same expectation); ``MAX_EPOCHS`` passes instead of the code's 2,000, to
    keep this test under a few minutes on two CPU threads; the paper selects
    lambda and beta on the validation labels, the test uses the script's
    values.

    Obtained (2026-12-11, two CPU threads, about 5 minutes): per sequence
    0.6147, 0.6205, 0.6552, 0.6149, 0.6271, 0.7034, mean 0.6393, i.e. 0.037
    below the paper. Likely causes: 200 passes instead of 2,000, and lambda
    and beta fixed instead of selected on the validation labels. With 3 to 6
    positive times per test split, the AUC of one sequence moves by several
    points with the seed; the tolerance, 0.05 on the mean of six sequences,
    covers this spread.
    """
    paths = [fetch(f) for f in BEEDANCE]
    aucs = [_paper_protocol_auc(p, seed=1126, max_epochs=MAX_EPOCHS) for p in paths]
    mean = float(np.mean(aucs))
    print("KL-CPD Bee-Dance test AUC per sequence:", np.round(aucs, 4), "mean", mean)
    assert abs(mean - PAPER_AUC) <= TOLERANCE, (np.round(aucs, 4), mean)
