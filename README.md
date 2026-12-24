<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/fchavelli/tsseg/main/assets/logo_dark.png">
    <img src="https://raw.githubusercontent.com/fchavelli/tsseg/main/assets/logo_light.png" alt="tsseg logo" width="160">
  </picture>
</p>

<h1 align="center">tsseg: Time Series Segmentation in Python</h1>

<p align="center">
  Change points, recurring states and online alarms: 50 detectors behind one scikit-learn-style API
</p>

<p align="center">
  <a href="https://doi.org/10.1007/978-3-032-37685-5_41"><img src="https://img.shields.io/badge/paper-ECML--PKDD%202026-8250df" alt="Paper: ECML-PKDD 2026"></a>
  <a href="https://pypi.org/project/tsseg/"><img src="https://img.shields.io/pypi/v/tsseg?logo=pypi&logoColor=white" alt="PyPI version"></a>
  <a href="https://pepy.tech/projects/tsseg"><img src="https://static.pepy.tech/badge/tsseg" alt="PyPI downloads"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-blue?logo=python&logoColor=white" alt="Python 3.10 | 3.11 | 3.12 | 3.13 | 3.14"></a>
  <a href="https://github.com/fchavelli/tsseg/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/fchavelli/tsseg/ci.yml?branch=main&label=CI&logo=github" alt="CI status"></a>
  <a href="https://github.com/fchavelli/tsseg/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-AGPL--3.0-blue" alt="License: AGPL-3.0"></a>
</p>

<p align="center">
  <a href="https://fchavelli.github.io/tsseg/"><b>Documentation</b></a> ·
  <a href="https://fchavelli.github.io/tsseg/examples/index.html"><b>Examples</b></a> ·
  <a href="https://huggingface.co/spaces/fchavelli/tsseg"><b>Live demo</b></a> ·
  <a href="https://fchavelli.github.io/tsseg/detectors/index.html"><b>Detectors</b></a> ·
  <a href="https://fchavelli.github.io/tsseg/taxonomy.html"><b>Taxonomy</b></a> ·
  <a href="https://fchavelli.github.io/tsseg/changelog.html"><b>Changelog</b></a> ·
  <a href="https://github.com/fchavelli/TSB-SEG"><b>Benchmark</b></a>
</p>

## What is tsseg?

A long recording is rarely uniform: a person walks, then sits; a machine starts,
runs, then fails. **tsseg** finds these segments. It answers three questions
about a time series:

| Question | Task | What you get |
| --- | --- | --- |
| **Where** does the behaviour change? | change point detection | the indices where a new segment starts: `[580, 1125, 2050, …]` |
| **Which** regime is each point in, and does it come back? | state detection | one label per time point: `[0, 0, …, 1, 1, …, 0, 0, …]` |
| **When** can a change be reported, as the points arrive? | online detection | events: the position of the change and the time of the alarm |

<p align="center">
  <img src="https://raw.githubusercontent.com/fchavelli/tsseg/main/assets/overview.svg" alt="Overview of tsseg: a multivariate series loaded from a labelled dataset (human activity, physiology, motion and surgery, industry and energy, animal behaviour, Earth observation) is segmented by a method from any family, behind one API, into change points and recurring states (A, B, then A again); metrics such as F1, Covering, ARI and the State Matching Score evaluate it against the truth" width="900">
</p>

The detectors, from classic methods to neural networks, are used in the same way
and compared with the same metrics. Pass a NumPy array of shape
`(n_timepoints, n_channels)`, a pandas Series or a DataFrame.

## Installation

```bash
pip install "tsseg[accelerators]"
```

This adds Numba, which speeds up many detectors and is needed by a few.
`pip install tsseg` installs the light core only. Some detectors need a heavier
library, such as PyTorch or Prophet: their page and their error message name the
extra to install, as in `pip install "tsseg[torch]"`. `pip install "tsseg[all]"`
installs everything. See the
[installation guide](https://fchavelli.github.io/tsseg/guides/installation.html) for the list of extras, conda,
CPU-only PyTorch and Python 3.14.

## Quick start

The three questions, on a motion-capture recording that comes with tsseg:

```python
from tsseg import load_mocap
from tsseg.algorithms import BottomUpDetector, GridCPDetector, LaplacianDetector

# 4 channels (arms and legs); y holds the true activity of each time point
X, y = load_mocap(trial=0)  # X: (4579, 4), y: (4579,)

# Where does the movement change?
cps = BottomUpDetector(model="rbf", pen_scale="bic").fit_predict(X)
print(cps)  # [ 580 1125 2050 2465 3995]

# Which activity is each time point in?
states = LaplacianDetector(random_state=0).fit_predict(X)
print(states)  # [1 1 1 ... 0 0 0]

# When can each change be reported, as the points arrive?
online = GridCPDetector()
for start in range(0, len(X), 100):
    events = online.update(X[start : start + 100])  # changes found in this block
print(online.events_[["position", "detection_time"]][:3])
# [( 593,  638) (1152, 1414) (2168, 2203)]
```

Score the results against the true activities:

```python
from tsseg.algorithms.utils import extract_cps
from tsseg.metrics import Covering, StateMatchingScore

true_cps = extract_cps(y)  # [ 588 1200 2006 2530 3282 4048]
print(Covering().compute(true_cps, cps, n_timepoints=len(X))["score"])  # 0.748
print(StateMatchingScore().compute(y, states)["score"])  # 0.864
```

### Guided or non-guided

The detectors above are **non-guided**: they find the number of change points or
states themselves. If you know this number, a **guided** detector takes it in its
constructor:

```python
from tsseg.algorithms import DynpDetector

print(DynpDetector(model="rbf", n_cps=6).fit_predict(X))
# [ 595 1145 2160 2455 3300 4115]
```

Many detectors work in both modes. The
[getting started guide](https://fchavelli.github.io/tsseg/guides/getting-started.html) goes further, with plots.

## Detectors

Not sure which one to use? For change points, start with
`PeltDetector(pen_scale="bic")`: the default penalty of PELT, BinSeg and BottomUp
is an absolute value and depends on the units of the series, `pen_scale="bic"`
does not. For states, start with CLaP or Time2State.
[Choosing a detector](https://fchavelli.github.io/tsseg/detectors/choosing.html)
compares all of them by task, channels, mode, dependencies and running time, and
so does `tsseg.list_detectors()` from Python. The
[interactive taxonomy](https://fchavelli.github.io/tsseg/taxonomy.html) shows how the methods relate.

**Change points, on a complete series (28)**

| Approach | Detectors |
| --- | --- |
| Search with a cost or a gain | [PELT](https://fchavelli.github.io/tsseg/detectors/pelt.html), [BinSeg](https://fchavelli.github.io/tsseg/detectors/binseg.html), [BottomUp](https://fchavelli.github.io/tsseg/detectors/bottomup.html), [DynP](https://fchavelli.github.io/tsseg/detectors/dynp.html), [Window](https://fchavelli.github.io/tsseg/detectors/window.html), [Seeded BinSeg](https://fchavelli.github.io/tsseg/detectors/seeded_binseg.html), [AMOC](https://fchavelli.github.io/tsseg/detectors/amoc.html), [GGS](https://fchavelli.github.io/tsseg/detectors/ggs.html), [IGTS](https://fchavelli.github.io/tsseg/detectors/igts.html), [Cachalot](https://fchavelli.github.io/tsseg/detectors/cachalot.html), [l1 trend filtering](https://fchavelli.github.io/tsseg/detectors/l1tf.html) |
| Statistical and Bayesian models | [BOCD](https://fchavelli.github.io/tsseg/detectors/bocd.html), [BEAST](https://fchavelli.github.io/tsseg/detectors/beast.html), [MOSUM](https://fchavelli.github.io/tsseg/detectors/mosum.html), [E-Agglo](https://fchavelli.github.io/tsseg/detectors/eagglo.html), [ChangeFinder](https://fchavelli.github.io/tsseg/detectors/changefinder.html), [Prophet](https://fchavelli.github.io/tsseg/detectors/prophet.html) |
| Kernels, subspaces and classifiers | [RuLSIF](https://fchavelli.github.io/tsseg/detectors/rulsif.html), [iCID](https://fchavelli.github.io/tsseg/detectors/icid.html), [SST](https://fchavelli.github.io/tsseg/detectors/sst.html), [changeforest](https://fchavelli.github.io/tsseg/detectors/changeforest.html) |
| Recurring subsequences | [ClaSP](https://fchavelli.github.io/tsseg/detectors/clasp.html), [FLUSS](https://fchavelli.github.io/tsseg/detectors/fluss.html), [ESPRESSO](https://fchavelli.github.io/tsseg/detectors/espresso.html) |
| Neural networks | [KL-CPD](https://fchavelli.github.io/tsseg/detectors/klcpd.html), [TIRE](https://fchavelli.github.io/tsseg/detectors/tire.html), [TS-CP2](https://fchavelli.github.io/tsseg/detectors/tscp2.html), [tGLAD](https://fchavelli.github.io/tsseg/detectors/tglad.html) |

**Change points, online (12)**: [Bagel](https://fchavelli.github.io/tsseg/detectors/bagel.html), [BOCD online](https://fchavelli.github.io/tsseg/detectors/bocd_online.html), [BOCPDMS](https://fchavelli.github.io/tsseg/detectors/bocpdms.html), [ChangeFinder online](https://fchavelli.github.io/tsseg/detectors/changefinder_online.html), [ClaSS](https://fchavelli.github.io/tsseg/detectors/class.html), [FLOSS](https://fchavelli.github.io/tsseg/detectors/floss.html), [FOCuS](https://fchavelli.github.io/tsseg/detectors/focus.html), [gridcp](https://fchavelli.github.io/tsseg/detectors/gridcp.html), [mSSA-CPD](https://fchavelli.github.io/tsseg/detectors/mssa.html), [NEWMA](https://fchavelli.github.io/tsseg/detectors/newma.html), [NP-FOCuS](https://fchavelli.github.io/tsseg/detectors/npfocus.html), [ocd](https://fchavelli.github.io/tsseg/detectors/ocd.html).

**States (10)**

| Approach | Detectors |
| --- | --- |
| Probabilistic models | [Gaussian HMM](https://fchavelli.github.io/tsseg/detectors/gaussian_hmm.html), [HDP-HSMM](https://fchavelli.github.io/tsseg/detectors/hdp_hsmm.html), [AutoPlait](https://fchavelli.github.io/tsseg/detectors/autoplait.html), [TICC](https://fchavelli.github.io/tsseg/detectors/ticc.html), [Hidalgo](https://fchavelli.github.io/tsseg/detectors/hidalgo.html) |
| Clustering of windows or segments | [Laplacian](https://fchavelli.github.io/tsseg/detectors/laplacian.html), [CLaP](https://fchavelli.github.io/tsseg/detectors/clap.html) |
| Neural networks | [Time2State](https://fchavelli.github.io/tsseg/detectors/time2state.html), [E2USD](https://fchavelli.github.io/tsseg/detectors/e2usd.html), [SNLDS](https://fchavelli.github.io/tsseg/detectors/snlds.html) |

[`RandomDetector`](https://fchavelli.github.io/tsseg/detectors/random.html) is a random baseline for both tasks.

## Metrics

| Task | Metrics |
| --- | --- |
| Change points | `F1Score`, `GaussianF1Score`, `Covering`, `BidirectionalCovering`, `HausdorffDistance` |
| States | `AdjustedRandIndex`, `AdjustedMutualInformation`, `NormalizedMutualInformation`, `WeightedAdjustedRandIndex` (WARI), `WeightedNormalizedMutualInformation` (WNMI), `StateMatchingScore` (SMS) |
| Online alarms | `OnlineF1Score` |

The [evaluation guide](https://fchavelli.github.io/tsseg/evaluation.html) explains what each one measures and
which one to report. WARI, WNMI and SMS come from
[our NeurIPS 2025 paper](https://proceedings.neurips.cc/paper_files/paper/2025/hash/09425891e393e64b0535194a81ba15b7-Abstract-Conference.html).
The [TSB-SEG benchmark](https://github.com/fchavelli/TSB-SEG) (NeurIPS 2026) uses
these metrics to compare 26 of the detectors on 592 series from 8 datasets.

## Demo and examples

The [interactive demo](https://huggingface.co/spaces/fchavelli/tsseg) runs in the
browser, with nothing to install: load a series, run detectors and compare their
results.

<p align="center">
  <a href="https://huggingface.co/spaces/fchavelli/tsseg"><img src="https://raw.githubusercontent.com/fchavelli/tsseg/main/assets/demo.svg" alt="The sample dataset of the tsseg demo, a four-channel motion-capture recording: the ground truth (seven segments in four states, state A coming back three times), the change points found by BottomUp with an RBF cost without being told how many (Covering 0.75), and the states found by Time2State told that there are four (State Matching Score 0.93)" width="840"></a>
  <br>
  <sub>The demo on a bundled motion-capture recording: ground truth (top), change points found by
  BottomUp, non-guided (middle), and states found by Time2State, guided by the number of states (bottom).</sub>
</p>

The [examples](https://fchavelli.github.io/tsseg/examples/index.html) apply tsseg to public recordings, from a
night of sleep to the storm surge of Hurricane Sandy, and check each result
against a reference that the detector never sees. Two notebooks also run in the
browser:

- **Three questions about one time series**: change points, states and online alarms on simulated sensors.<br>
  [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fchavelli/tsseg/blob/main/examples/notebooks/three_questions.ipynb)
  [![Open in Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/fchavelli/tsseg/main?labpath=examples%2Fnotebooks%2Fthree_questions.ipynb)
- **Storm surge at a tide gauge**: the same questions on hourly sea levels around Hurricane Sandy.<br>
  [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fchavelli/tsseg/blob/main/examples/notebooks/tide_gauge.ipynb)
  [![Open in Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/fchavelli/tsseg/main?labpath=examples%2Fnotebooks%2Ftide_gauge.ipynb)

## Contributing

Bug reports, questions and new detectors are welcome in the
[issues](https://github.com/fchavelli/tsseg/issues). From a clone:

```bash
make test                                # run the test suite, as in CI (long)
make test PYTEST_ARGS="-k PeltDetector"  # run a selection of tests
make lint                                # ruff check + ruff format --check, as in CI
make typecheck                           # mypy on the core modules
make docs                                # build the documentation, as in CI (needs tsseg[docs])
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the contribution workflow and the
[development guide](https://fchavelli.github.io/tsseg/guides/contributing.html)
for the setup, code style and tests a new detector must pass. Participation
follows the [Code of Conduct](CODE_OF_CONDUCT.md). For help, see
[Support](SUPPORT.md); report vulnerabilities privately using the
[security policy](SECURITY.md).

## Citation

<p align="center">
  <a href="https://doi.org/10.1007/978-3-032-37685-5_41"><img src="https://raw.githubusercontent.com/fchavelli/tsseg/main/assets/ecml-pkdd-2026-banner.svg" alt="Published at ECML-PKDD 2026 (Demo Track, Naples): tsseg: An Interactive Toolkit for Time Series Segmentation, Lecture Notes in Computer Science, Springer, doi:10.1007/978-3-032-37685-5_41" width="820"></a>
</p>

If tsseg helps your work, please cite the
[ECML-PKDD 2026 paper](https://doi.org/10.1007/978-3-032-37685-5_41) (also
available from GitHub's *Cite this repository* button, through
[`CITATION.cff`](https://github.com/fchavelli/tsseg/blob/main/CITATION.cff)):

```bibtex
@inproceedings{tsseg2026,
  title     = {tsseg: An Interactive Toolkit for Time Series Segmentation},
  author    = {Chavelli, F{\'e}lix and Ermshaus, Arik and Yang, Fan and Sch{\"a}fer, Patrick and Paparrizos, John and Boniol, Paul},
  booktitle = {Machine Learning and Knowledge Discovery in Databases. Applied Data Science Track, Demo Track and Industrial Track},
  series    = {Lecture Notes in Computer Science},
  year      = {2026},
  pages     = {391--394},
  publisher = {Springer Nature Switzerland},
  doi       = {10.1007/978-3-032-37685-5_41}
}
```

<details>
<summary>Citing the TSB-SEG benchmark, or the WARI, WNMI and SMS metrics</summary>

If you compare segmentation methods, or use the results of the
[TSB-SEG benchmark](https://github.com/fchavelli/TSB-SEG), please also cite:

```bibtex
@inproceedings{chavelli2026tsbseg,
  title     = {{TSB-SEG}: A Systematic Time-Series Segmentation Benchmark},
  author    = {Chavelli, F{\'e}lix and Ermshaus, Arik and Yang, Fan and Sch{\"a}fer, Patrick and Paparrizos, John and Boniol, Paul},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS), Evaluations and Datasets Track},
  year      = {2026}
}
```

If you use WARI, WNMI or SMS, please also cite:

```bibtex
@inproceedings{chavelli2025interpretable,
  title     = {Toward Interpretable Evaluation Measures for Time Series Segmentation},
  author    = {Chavelli, F{\'e}lix and Boniol, Paul and Thomazo, Micha{\"e}l},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2025}
}
```

</details>

Each detector also cites its original paper on its
[documentation page](https://fchavelli.github.io/tsseg/detectors/index.html).

## Contributors

- Félix Chavelli (Inria, ENS, Paris)
- Arik Ermshaus (Humboldt-Universität, Berlin)
- Fan Yang (The Ohio State University, Columbus)
- Paul Boniol (Inria, ENS, Paris)
- Patrick Schäfer (Humboldt-Universität, Berlin)
- John Paparrizos (The Ohio State University, Columbus; Aristotle University of Thessaloniki)

## License

The code of tsseg is released under the [AGPL-3.0](https://github.com/fchavelli/tsseg/blob/main/LICENSE).

### Third-party components

Several algorithms and metrics bundle adapted or vendored code. Redistribution
permission is unverified for AutoPlait, the E2USD-specific code, ESPRESSO, TIRE
and TS-CP². Their files ship in the wheel with every installation, including
installations without optional dependencies.

<details>
<summary>Components, licenses and sources</summary>

| Component | License | Source |
|---|---|---|
| `aeon` (base, EAgglo, GGS, Hidalgo, IGTS) | BSD-3 | [aeon-toolkit/aeon](https://github.com/aeon-toolkit/aeon) |
| `ruptures/` (vendored v1.1.8) | BSD-2 | [deepcharles/ruptures](https://github.com/deepcharles/ruptures) |
| `bagel/` (NumPy port of the C++ core of bagel-changepoint 1.8.2) | GPL-2.0-or-later | [zoeyyang404/bagel-changepoint](https://github.com/zoeyyang404/bagel-changepoint) |
| `bocd/` | MIT | [hildensia/bayesian_changepoint_detection](https://github.com/hildensia/bayesian_changepoint_detection) |
| `bocpdms/` (NumPy port of the BOCPDMS recursion, commit `f2dbdb5`) | MIT | [alan-turing-institute/bocpdms](https://github.com/alan-turing-institute/bocpdms) |
| `beast/` (wraps Rbeast, not bundled) | GPL-2.0-or-later | [zhaokg/Rbeast](https://github.com/zhaokg/Rbeast) |
| `clap/` (ClaSP / CLaP) | BSD-3 | [ermshaua/claspy](https://github.com/ermshaua/claspy) |
| `class_streaming/` (ClaSS) | BSD-3 | [ermshaua/claspy](https://github.com/ermshaua/claspy) (`claspy/streaming`, 0.2.8) |
| `ggs/` (adapted from aeon, itself from the authors' code) | BSD-3 and BSD-2 | [aeon-toolkit/aeon](https://github.com/aeon-toolkit/aeon); [cvxgrp/GGS](https://github.com/cvxgrp/GGS) |
| `focus/` (Gaussian, multivariate and non-parametric cores of focus-cpt 0.1.11) | GPL-3.0-or-later | [gtromano/unified_focus](https://github.com/gtromano/unified_focus) |
| `gridcp/` (grid, alarm rule and per-channel Gaussian scores of gridcp 0.1.0) | MIT | [peraugustmoen/gridcp](https://github.com/peraugustmoen/gridcp) |
| `icid/` | GPLv3 | [IsolationKernel/iCID](https://github.com/IsolationKernel/iCID) |
| `klcpd/` (port of the official code to current PyTorch) | BSD-3 | [OctoberChang/klcpd_code](https://github.com/OctoberChang/klcpd_code) |
| `laplacian/` (recurrence and diagonal median filter from librosa; Louvain from NetworkX) | ISC; BSD-3 | [librosa/librosa](https://github.com/librosa/librosa); [networkx/networkx](https://github.com/networkx/networkx) |
| `mosum/` (statistic, thresholds, bottom-up merging and localised pruning of the R package mosum 1.3.0) | GPL (>= 3) | [CRAN: mosum](https://CRAN.R-project.org/package=mosum) |
| `ocd/` (online statistics, declaration rule and Monte Carlo thresholds of the R package ocd 1.1) | GPL-3 | [CRAN: ocd](https://CRAN.R-project.org/package=ocd) |
| `rulsif/` (port of the authors' MATLAB code) | MIT | [anewgithubname/change_detection](https://github.com/anewgithubname/change_detection) |
| `snlds/vendor/` | Apache-2.0 | [google-research/snlds](https://github.com/google-research/google-research/tree/master/snlds) |
| `autoplait/` (translation of the authors' C code) | not specified | [Matsubara et al.](https://www.dm.sanken.osaka-u.ac.jp/~yasuko/software.html) |
| `e2usd/` | not specified; parts Apache-2.0 and MIT | [AI4CTS/E2Usd](https://github.com/AI4CTS/E2Usd); parts from [White-Link/UnsupervisedScalableRepresentationLearningTimeSeries](https://github.com/White-Link/UnsupervisedScalableRepresentationLearningTimeSeries) and [thuml/Autoformer](https://github.com/thuml/Autoformer) |
| `espresso/` | not specified | [cruiseresearchgroup/ESPRESSO](https://github.com/cruiseresearchgroup/ESPRESSO) |
| `ticc/` | BSD-2 | [davidhallac/TICC](https://github.com/davidhallac/TICC) |
| `time2state/` | MIT; parts Apache-2.0 and MIT | [Lab-ANT/Time2State](https://github.com/Lab-ANT/Time2State); parts from [White-Link/UnsupervisedScalableRepresentationLearningTimeSeries](https://github.com/White-Link/UnsupervisedScalableRepresentationLearningTimeSeries) and [locuslab/TCN](https://github.com/locuslab/TCN) |
| `tire/` | not specified | [De Ryck, De Vos & Bertrand (KU Leuven)](https://github.com/deryckt/TIRE) |
| `tscp2/` | not specified | [Cruise Research Group](https://github.com/cruiseresearchgroup/TSCP2) |
| `metrics/` (weighted state scores, change point F1 and Covering) | BSD-3-Clause and MIT | [scikit-learn, TSSB and TCPDBench notices](tsseg/metrics/LICENSE) |

Each directory above that bundles code under a published license contains a
copy of it (`LICENSE`). The aeon license is copied in
`eagglo/`, `ggs/`, `hidalgo/` and `igts/` (in `ggs/`, followed by the
license of cvxgrp/GGS, from which aeon adapted its code), and in the opening
comment of `tsseg/algorithms/base.py`, whose base classes are adapted from
aeon. The sources marked *not specified* publish no license. The
`LICENSE` files of `time2state/` and `e2usd/` also hold the licenses of the parts that these detectors take from other projects (the
causal CNN encoder and `Dataset` class of Franceschi et al., 2019, partly
from locuslab/TCN; the decomposition blocks of Autoformer), with the changes
made to them; that of `e2usd/` covers these parts only. Rbeast, which `beast/` only wraps, is installed by `tsseg[beast]`;
tsseg follows the license of its R package, GPL (>= 2), although its PyPI
wheel declares MIT.

</details>
