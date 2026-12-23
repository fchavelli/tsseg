# SPDX-License-Identifier: AGPL-3.0-only
"""Matched tasks: same data, objective and settings in every library.

TASKS[name] = (data, {implementation: function(X) -> list of change points or labels}).
Change points are the first index of each new segment, without 0 and n.
Imports are inside the functions' factories, so that a process only loads the
library that it measures.
"""

import numpy as np

SD = 0.6


def mean_shifts(n, d, seed, changes=4):
    """Piecewise constant mean, Gaussian noise of standard deviation 0.6."""
    rng = np.random.default_rng(seed)
    bounds = np.linspace(0, n, changes + 2).astype(int)
    levels = np.linspace(1.4, 2.4, d)
    x = rng.normal(0, SD, (n, d))
    for k, (a, b) in enumerate(zip(bounds[:-1], bounds[1:], strict=True)):
        x[a:b] += (k % 2) * levels
    return x


def periodic(
    n, seed, periods=(20, 20, 35, 20), shapes=("sine", "square", "sine", "saw")
):
    """One channel whose repeated pattern changes at regular intervals."""
    rng = np.random.default_rng(seed)
    parts, size = [], n // len(periods)
    for p, shape in zip(periods, shapes, strict=False):
        t = np.arange(size) / p
        parts.append(
            {
                "sine": np.sin(2 * np.pi * t),
                "square": np.sign(np.sin(2 * np.pi * t)),
                "saw": 2 * (t % 1) - 1,
            }[shape]
        )
    x = np.concatenate(parts)
    return (x + rng.normal(0, 0.1, x.size))[:, None]


def cuts(bkps, n):
    return sorted(int(b) for b in np.asarray(bkps).ravel() if 0 < b < n)


def penalty(X):
    return 2 * X.shape[1] * np.log(len(X)) * SD**2


# ----------------------------------------------------------------- factories
def tsseg(name, **kw):
    from tsseg import algorithms

    cls = getattr(algorithms, name)

    def run(X):
        args = {k: (v(X) if callable(v) else v) for k, v in kw.items()}
        out = np.asarray(cls(**args).fit_predict(X))
        return out.tolist()

    return run


def ruptures(name, how, **kw):
    import ruptures as rpt

    def run(X):
        args = {k: (v(X) if callable(v) else v) for k, v in how.items()}
        return cuts(getattr(rpt, name)(**kw).fit(X).predict(**args), len(X))

    return run


def skchange_pelt(min_size):
    from skchange.detectors import PELT
    from skchange.interval_scorers import L2Cost

    def run(X):
        return cuts(
            PELT(cost=L2Cost(), penalty=penalty(X), min_segment_length=min_size)
            .fit(X)
            .predict(X),
            len(X),
        )

    return run


def aeon(name, univariate=False, **kw):
    import aeon.segmentation as a

    def run(X):
        args = {k: (v(X) if callable(v) else v) for k, v in kw.items()}
        model = getattr(a, name)(**args)
        x = X[:, 0] if univariate else X
        out = np.asarray(
            model.fit_predict(x) if univariate else model.fit_predict(x, axis=0)
        )
        return sorted(out.tolist()) if len(out) < len(X) else out.tolist()

    return run


def aeon_igts(k_max, step):
    """aeon's search on the channels that Eq. 12-13 of the paper ask for.

    tsseg builds them itself: each channel scaled to [0, 1], and its complement.
    """
    from aeon.segmentation import InformationGainSegmenter

    def run(X):
        z = (X - X.min(0)) / (X.max(0) - X.min(0))
        labels = InformationGainSegmenter(k_max=k_max, step=step).fit_predict(
            np.hstack([z, z.max(0) - z]), axis=0
        )
        return np.asarray(labels).tolist()

    return run


def claspy_clasp(window):
    from claspy.segmentation import BinaryClaSPSegmentation

    def run(X):
        return cuts(
            BinaryClaSPSegmentation(window_size=window, n_jobs=1).fit_predict(X[:, 0]),
            len(X),
        )

    return run


def claspy_clap(window):
    from claspy.segmentation import BinaryClaSPSegmentation
    from claspy.state_detection import AgglomerativeCLaPDetection

    def run(X):
        found = BinaryClaSPSegmentation(window_size=window, n_jobs=1).fit_predict(
            X[:, 0]
        )
        model = AgglomerativeCLaPDetection(
            window_size=window, n_jobs=1, random_state=42
        ).fit(X[:, 0], found)
        return np.asarray(model.predict(sparse=False)).tolist()

    return run


def stumpy_fluss(window, regimes):
    import stumpy

    def run(X):
        x = X[:, 0].astype(float)
        mp = stumpy.stump(x, m=window)
        _, places = stumpy.fluss(mp[:, 1], L=window, n_regimes=regimes, excl_factor=5)
        return cuts(places, len(x))

    return run


def changeforest_direct():
    from changeforest import Control, changeforest

    def run(X):
        control = Control(
            minimal_relative_segment_length=0.05,
            random_forest_n_jobs=1,
            seed=0,
            random_forest_n_estimators=20,
        )
        return cuts(
            changeforest(X, "random_forest", "bs", control).split_points(), len(X)
        )

    return run


def claspy_stream(window, size):
    from claspy.streaming.segmentation import StreamingClaSPSegmentation

    def run(X):
        model = StreamingClaSPSegmentation(
            n_timepoints=size, n_warmup=size, window_size=window, jump=5, log_cps=True
        )
        for value in X[:, 0]:
            model.update(value)
        return sorted(int(c) for c in model.change_points)

    return run


L2 = dict(model="l2", min_size=2)
FOUR = dict(n_bkps=4)
PEN = dict(pen=penalty)
gamma = 0.25

TASKS = {
    "pelt-l2-d1": (
        lambda: mean_shifts(1000, 1, 1),
        {
            "tsseg": lambda: tsseg("PeltDetector", jump=1, penalty=penalty, **L2),
            "tsseg (Python)": lambda: tsseg(
                "PeltDetector", jump=1, penalty=penalty, backend="python", **L2
            ),
            "ruptures": lambda: ruptures("Pelt", PEN, jump=1, **L2),
            "ruptures (C kernel)": lambda: ruptures(
                "KernelCPD", PEN, kernel="linear", min_size=2
            ),
            "skchange": lambda: skchange_pelt(2),
        },
    ),
    "pelt-l2-d3": (
        lambda: mean_shifts(1000, 3, 2),
        {
            "tsseg": lambda: tsseg("PeltDetector", jump=1, penalty=penalty, **L2),
            "tsseg (Python)": lambda: tsseg(
                "PeltDetector", jump=1, penalty=penalty, backend="python", **L2
            ),
            "ruptures": lambda: ruptures("Pelt", PEN, jump=1, **L2),
            "ruptures (C kernel)": lambda: ruptures(
                "KernelCPD", PEN, kernel="linear", min_size=2
            ),
            "skchange": lambda: skchange_pelt(2),
        },
    ),
    "pelt-rbf-d3": (
        lambda: mean_shifts(1000, 3, 3),
        {
            "tsseg": lambda: tsseg(
                "PeltDetector",
                model="rbf",
                min_size=2,
                jump=1,
                penalty=5.0,
                cost_params={"gamma": gamma},
            ),
            "tsseg (Python)": lambda: tsseg(
                "PeltDetector",
                model="rbf",
                min_size=2,
                jump=1,
                penalty=5.0,
                cost_params={"gamma": gamma},
                backend="python",
            ),
            "ruptures": lambda: ruptures(
                "Pelt",
                dict(pen=5.0),
                model="rbf",
                min_size=2,
                jump=1,
                params={"gamma": gamma},
            ),
            "ruptures (C kernel)": lambda: ruptures(
                "KernelCPD",
                dict(pen=5.0),
                kernel="rbf",
                min_size=2,
                params={"gamma": gamma},
            ),
        },
    ),
    "dynp-l2-d3": (
        lambda: mean_shifts(500, 3, 4),
        {
            "tsseg": lambda: tsseg("DynpDetector", n_cps=4, jump=1, **L2),
            "tsseg (Python)": lambda: tsseg(
                "DynpDetector", n_cps=4, jump=1, backend="python", **L2
            ),
            "ruptures": lambda: ruptures("Dynp", FOUR, jump=1, **L2),
            "ruptures (C kernel)": lambda: ruptures(
                "KernelCPD", FOUR, kernel="linear", min_size=2
            ),
        },
    ),
    "binseg-l2-d1": (
        lambda: mean_shifts(5000, 1, 5),
        {
            "tsseg": lambda: tsseg("BinSegDetector", n_cps=4, jump=1, **L2),
            "tsseg (Python)": lambda: tsseg(
                "BinSegDetector", n_cps=4, jump=1, backend="python", **L2
            ),
            "ruptures": lambda: ruptures("Binseg", FOUR, jump=1, **L2),
            "aeon": lambda: aeon(
                "BinSegmenter", univariate=True, n_cps=4, model="l2", min_size=2, jump=1
            ),
        },
    ),
    "bottomup-l2-d3": (
        lambda: mean_shifts(5000, 3, 6),
        {
            "tsseg": lambda: tsseg("BottomUpDetector", n_cps=4, jump=5, **L2),
            "tsseg (Python)": lambda: tsseg(
                "BottomUpDetector", n_cps=4, jump=5, backend="python", **L2
            ),
            "ruptures": lambda: ruptures("BottomUp", FOUR, jump=5, **L2),
        },
    ),
    "window-l2-d3": (
        lambda: mean_shifts(5000, 3, 7),
        {
            "tsseg": lambda: tsseg("WindowDetector", width=100, n_cps=4, jump=5, **L2),
            "tsseg (Python)": lambda: tsseg(
                "WindowDetector", width=100, n_cps=4, jump=5, backend="python", **L2
            ),
            "ruptures": lambda: ruptures("Window", FOUR, width=100, jump=5, **L2),
        },
    ),
    "clasp": (
        lambda: periodic(4000, 8),
        {
            "tsseg": lambda: tsseg("ClaspDetector", window_size=20, n_jobs=1),
            "claspy": lambda: claspy_clasp(20),
        },
    ),
    "clap": (
        lambda: periodic(4000, 8),
        {
            "tsseg": lambda: tsseg(
                "ClapDetector", window_size=20, n_jobs=1, random_state=42
            ),
            "claspy": lambda: claspy_clap(20),
        },
    ),
    "fluss": (
        lambda: periodic(4000, 9),
        {
            "tsseg": lambda: tsseg("FLUSSDetector", window_size=20, n_segments=4),
            "stumpy": lambda: stumpy_fluss(20, 4),
            "aeon": lambda: aeon(
                "FLUSSSegmenter", univariate=True, period_length=20, n_regimes=4
            ),
        },
    ),
    "eagglo": (
        lambda: mean_shifts(400, 3, 10),
        {
            "tsseg": lambda: tsseg("EAggloDetector"),
            "aeon": lambda: aeon("EAggloSegmenter"),
        },
    ),
    "ggs": (
        lambda: mean_shifts(600, 3, 11),
        {
            "tsseg": lambda: tsseg(
                "GreedyGaussianDetector", k_max=4, lamb=1.0, random_state=0
            ),
            "aeon": lambda: aeon(
                "GreedyGaussianSegmenter", k_max=4, lamb=1.0, random_state=0
            ),
        },
    ),
    "igts": (
        lambda: np.abs(mean_shifts(1000, 3, 12)),
        {
            "tsseg": lambda: tsseg("InformationGainDetector", k_max=4, step=5),
            "aeon": lambda: aeon_igts(4, 5),
        },
    ),
    "changeforest": (
        lambda: mean_shifts(500, 3, 13),
        {
            "tsseg": lambda: tsseg(
                "ChangeForestDetector",
                minimal_relative_segment_length=0.05,
                random_forest_n_estimators=20,
                random_forest_n_jobs=1,
                random_state=0,
            ),
            "changeforest": lambda: changeforest_direct(),
        },
    ),
    "class-stream": (
        lambda: periodic(6000, 14),
        {
            "tsseg": lambda: tsseg(
                "ClaSSDetector", window_size=20, sliding_window_size=2000
            ),
            "claspy": lambda: claspy_stream(20, 2000),
        },
    ),
}
