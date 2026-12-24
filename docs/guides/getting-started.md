# Getting started

This quick guide shows how to install `tsseg`, load a time series and run a
segmentation detector. The instructions assume Python 3.10+ and a virtual
environment. To try tsseg in the browser instead, open the notebooks of the
[Examples](../examples/index) section in Colab or Binder.

## Installation

From PyPI, in a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install "tsseg[accelerators]"
```

`accelerators` adds Numba. The examples below also run without it, but the state
detector then takes more than a minute instead of a few seconds. Detectors built
on heavier libraries need another extra, such as `tsseg[torch]`, or `tsseg[all]`
for all of them (see [Installation](installation)).

From source, for development:

```bash
git clone https://github.com/fchavelli/tsseg.git
cd tsseg
python -m venv .venv
source .venv/bin/activate
pip install -e ".[all,dev]"
```

`make install` runs these steps in `.venv`. With conda, `make install-conda`
creates the `tsseg-env` environment from `environment.yml` instead.

## Three kinds of output

A detector answers one of three questions, and its output has the matching
form:

| Question | Detectors | Output |
| --- | --- | --- |
| Where does the series change? | change point detection | sorted indices, each the first point of a new segment (without 0 and n) |
| Which segments are in the same state? | state detection | one integer label per point |
| When does the change get noticed, as the points arrive? | online change point detection | events: estimated `position` and `detection_time` of the alarm |

The examples below use one series of 600 points in three segments, the last
one in the same state as the first:

```python
import numpy as np

rng = np.random.default_rng(42)
seg_lengths = [200, 150, 250]
segments = [
    rng.normal(mu, 0.5, length) for mu, length in zip([-0.5, 0.8, -0.5], seg_lengths)
]
series = np.concatenate(segments)[:, None]  # shape (n_points, n_channels)
```

### Change points

`PeltDetector` needs no optional dependency and finds the number of change
points itself:

```python
from tsseg.algorithms import PeltDetector

change_points = PeltDetector(pen_scale="bic").fit_predict(series)
print(change_points)  # [200 350]
```

### States

`GaussianHMMDetector` returns one label per point and chooses the number of
states by BIC. The first and last segments get the same label; the integers
themselves carry no meaning:

```python
from tsseg.algorithms import GaussianHMMDetector

states = GaussianHMMDetector(random_state=0).fit_predict(series)
print(states[[0, 200, 350]])  # [0 1 0]
```

A state detector also gives change points, where its labels change
({func}`tsseg.algorithms.utils.extract_cps`).

### Online alarms

An online detector reads the points as they arrive and reports each change
once, in an event log. `position` estimates where the change happened and
`detection_time` is the last point read when the alarm was raised, so their
difference is the delay. Here `FOCuSDetector` is given the noise level and
calibrates its threshold on the first 100 points, then reads the rest in
blocks of 100:

```python
from tsseg.algorithms import FOCuSDetector

detector = FOCuSDetector(sigma=0.5, n_calibration=100)
for block in np.array_split(series, 6):
    events = detector.update(block)  # events raised during this block
print(detector.events_[["position", "detection_time"]].tolist())
# [(200, 201), (350, 354)]
```

The {ref}`online detectors <online-detectors>` section explains the `update` API
and how to choose an alarm threshold, and [Evaluation](../evaluation) gives
the metrics for each output.

### Plots

{func}`tsseg.plotting.plot_segmentation` draws a series with what was found in
it. `plot_segmentation(series, change_points, states=states)` gives this figure:

![The series, with its two change points as lines and its two states as coloured bands](../_static/img/plot-segmentation.png)

For an online detector, give it the `position` column of `detector.events_` as
change points and the `detection_time` column as `alarm_times`. The function
needs Matplotlib (`pip install "tsseg[plot]"`).

Most detectors expose the `fit`, `predict`, and `fit_predict` methods and share
metadata tags (see [Detectors](../detectors/index)).
[Choosing a detector](../detectors/choosing) compares them by task, input,
supervision and dependencies.

## Guided (semi-supervised) usage

When the number of change points or states is known, detectors with the
`capability:semi_supervised` tag take it in their constructor (the parameter
name depends on the detector: `n_cps`, `n_segments`, `n_states`, ...):

```python
from tsseg.algorithms import DynpDetector

print(DynpDetector.get_class_tag("capability:semi_supervised"))  # True
change_points = DynpDetector(n_cps=2).fit_predict(series)
states = GaussianHMMDetector(n_states=2, random_state=0).fit_predict(series)
```

**Important:** For the detectors shown here, `y` does not supply the number of
change points or states. Set `n_cps` or `n_states` in the constructor to guide
segmentation. For unsupervised use, choose a detector with the
`capability:unsupervised` tag set to `True`, such as
`PeltDetector(pen_scale="bic")` or
`GaussianHMMDetector(n_states=None, random_state=0)`. `DynpDetector` always
uses a specified count (`n_cps=1` by default); omitting it does not make the
detector unsupervised.

Supply a count from a protocol or other information available at prediction
time. See [Comparing detectors across recordings](recording-evaluation) for
an example with a fixed review budget and held-out evaluation.

## Running the test suite

To ensure your environment is healthy (the full suite takes a long time; select
tests with `-k`):

```bash
python -m pytest tests/
python -m pytest tests/algorithms -k PeltDetector
```

`make test`, `make lint` and `make docs` run the same commands as the test,
lint and documentation jobs of the CI (select tests with
`make test PYTEST_ARGS="-k PeltDetector"`).
