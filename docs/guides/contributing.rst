Contributions
=============

We welcome contributions to ``tsseg``! Whether it's adding a new algorithm, improving documentation, or fixing bugs, your help is appreciated.

Community guidelines
--------------------

The `contribution workflow <https://github.com/fchavelli/tsseg/blob/main/CONTRIBUTING.md>`_
covers reporting issues, preparing a change, and opening a pull request.
All participants are expected to follow the
`Code of Conduct <https://github.com/fchavelli/tsseg/blob/main/CODE_OF_CONDUCT.md>`_.
For usage questions, see
`Support <https://github.com/fchavelli/tsseg/blob/main/SUPPORT.md>`_.
Report vulnerabilities privately using the
`security policy <https://github.com/fchavelli/tsseg/blob/main/SECURITY.md>`_.

Development Setup
-----------------

1.  **Fork and Clone**:
    Fork the repository on GitHub and clone it locally.

    .. code-block:: bash

        git clone https://github.com/fchavelli/tsseg.git
        cd tsseg

2.  **Install Development Dependencies**:
    We use ``ruff`` for linting/formatting, ``mypy`` for the types and
    ``pytest`` for testing, all in the ``dev`` extra. In a virtual environment:

    .. code-block:: bash

        python -m venv .venv
        source .venv/bin/activate
        pip install -e ".[all,dev]"

    ``make install`` runs these steps (``make help`` lists its options:
    ``EXTRAS``, ``VENV``, ``VENV_PYTHON``, ``TORCH_INDEX_URL``);
    ``make install-conda`` creates the conda environment ``tsseg-env`` from
    ``environment.yml`` instead. To install what the CI installs, with the CPU
    build of torch:

    .. code-block:: bash

        pip install torch --index-url https://download.pytorch.org/whl/cpu
        pip install -e ".[dev,aeon,prophet,tglad,beast,changeforest,fluss,l1tf]"

Code Style
----------

This project adheres to strict code quality standards to maintain professional reliability.

-   **Linting**: use ``ruff check tsseg`` to catch errors.
-   **Formatting**: use ``ruff format tsseg`` to auto-format code (Black-compatible).

You can also run ``make lint`` which combines both. Please ensure all checks
pass before submitting a Pull Request.

-   **Types**: ``make typecheck`` runs ``mypy`` on the core modules listed in
    ``[tool.mypy]`` of ``pyproject.toml``: the base classes, the parameter
    schemas, ``tsseg.testing``, ``tsseg.metrics`` and ``tsseg.data``.

Every function of these modules needs annotations. Users' type checkers read
them, since the package ships ``py.typed``: annotate what a function accepts,
lists included, not only what it is usually given. ``tests/typing_usage.py``
holds typical calls with the types they must have. Errors inside the detectors
are not reported yet.

Constructor compatibility
-------------------------

Detector constructors expose keyword-only parameters, with
``axis: int = 0`` last (``0`` means time along rows, ``1`` along columns).
Use names at construction, for example ``BOCDDetector(hazard_lambda=1000)``.
A positional call such as ``BOCDDetector(1000)`` raises ``TypeError``: the
legacy positional mappings of 0.5.x, which emitted ``FutureWarning``, were
removed in 0.6.0. New detectors take keyword-only parameters with ``axis``
last; ``tests/algorithms/test_constructor_compatibility.py`` checks every
public detector.

Testing
-------

Run the test suite using pytest:

.. code-block:: bash

    pytest tests/

``make test`` runs the same command as the test job of the CI
(``pytest --tb=short -q``). The full suite takes about an hour; pass a
selection in ``PYTEST_ARGS``:

.. code-block:: bash

    make test PYTEST_ARGS="tests/algorithms -k PeltDetector"

``make test-fast`` leaves out the tests marked ``slow`` and takes a few
minutes. It does not run the detectors that are slow to train or compile
(``SLOW_DETECTORS`` in ``tests/algorithms/conftest.py``): for these, use the
selection above. The CI runs the slow tests too.

To see which lines and branches a selection leaves out, add ``--cov``:

.. code-block:: bash

    pytest --cov --cov-report=term-missing:skip-covered tests/test_metrics.py

Code that numba compiles is reported as not run, even when it was. To find what
a test should check, prefer a wrong input or a broken detector to a missing line.

The general suite can skip tests for missing optional dependencies.
A separate workflow runs on pull requests that touch the package, tests,
dependency declarations or the workflow itself. It also runs on manual
request. Each numerical extra has a Linux job on Python 3.12 with its
own installation and test selection. These jobs cover the separate TS-CP² and
SNLDS TensorFlow stacks, PyTorch and tGLAD, Numba, Rbeast, changeforest, stumpy,
OSQP, aeon and Prophet. The aeon job also installs CPU PyTorch for CLaP's
MultiRocket-Hydra classifier. A skipped or expected-failure test fails the job.
The Rbeast seasonal and CPU-affinity checks run in child processes and report
child failures.

Use the same runner locally with the extra and the selected test files or
node IDs from ``.github/workflows/optional-backends.yml``.

.. code-block:: bash

    python -m pip install -e ".[snlds]" "pytest>=8.0"
    python .github/scripts/run_required_tests.py tests/algorithms/test_snlds_numerics.py

A separate job installs the core package and pytest in a fresh environment.
It sets ``TSSEG_TEST_NO_EXTRAS=1`` for ``tests/test_optional_dependencies.py``
to check actual dependency absence, detector imports and installation hints.

The main workflow skips the test job when only documentation changed: files under
``docs/`` (except ``docs/examples/``, whose data the tests check) or
``assets/``, Markdown files and ``CITATION.cff``. A pull request is compared
with its base branch, a push to ``main`` with the last commit whose CI run
succeeded; tags always run the tests. Lint and the documentation build always
run.

The installed-package jobs also run when the getting-started guide changes,
because they execute its Python examples. The
:doc:`installation guide <installation>` lists the platform and dependency
profiles those jobs cover.

When adding a new feature, please include relevant tests in ``tests/``.
If adding a new algorithm, ensure it passes the common estimator checks (see :doc:`../detectors/index`).

Algorithm test suite
^^^^^^^^^^^^^^^^^^^^

New and changed integrations follow :doc:`integration_policy`. Record accepted
variants and remaining work in :doc:`integration_decisions` before describing an
integration as stable or paper-equivalent.

.. toctree::
   :hidden:

   integration_policy
   integration_decisions

The ``tests/algorithms/`` directory contains a scikit-learn-style test suite
that **automatically discovers** every algorithm listed in
``tsseg.algorithms.__all__``.  Adding a new detector to ``__all__`` is
sufficient for it to be exercised by all generic checks – no manual test
registration required. Then run ``make catalog``, which updates the data of
``tsseg.list_detectors`` (``tsseg/_catalog.json``) from the tags and the
constructor; a test fails while this file differs from the code.

Fitted status is reported by ``is_fitted`` and ``__sklearn_is_fitted__``;
scikit-learn's default ``check_is_fitted`` and TSSEG's ``_check_is_fitted``
use that status. ``metadata_`` is available from construction for compatibility,
and diagnostics left by a failed fit or explicitly kept by ``reset(keep=...)``
do not establish fitted status. A completed ``fit`` sets it; ``reset`` and
cloning clear it; pickling preserves it. If fitting fails after its initial
reset, the estimator remains unfitted. The pre-reset ``requires_y`` rejection preserves
an existing fit, since it changes no fitted state.

``fit_is_empty=True`` allows prediction and online updates without calling
``fit``. This capability is distinct from completed fitting: those operations
do not set ``is_fitted``. For online detectors, ``reset_stream`` preserves the
fit status, while ``reset`` discards it. An explicit
``check_is_fitted(estimator, attributes=...)`` checks attribute presence, as
specified by scikit-learn, rather than consulting the fit flag.

.. _checking-third-party-segmenter:

Checking a third-party segmenter
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Use :func:`tsseg.testing.check_segmenter` from an installed ``tsseg`` to
exercise your estimator with small series that meet its input and warm-up
requirements. Tests that need training labels can pass ``y``. Configure any
guided counts on the estimator before calling the checker.

Save this example as a Python script so pickle can resolve the estimator
class by its module and name.

.. code-block:: python

    import numpy as np

    from tsseg.algorithms.base import BaseSegmenter
    from tsseg.testing import check_segmenter


    class JumpSegmenter(BaseSegmenter):
        """Report the first point after each large jump in a univariate series."""

        def __init__(self, *, threshold=2.0, axis=0):
            self.threshold = threshold
            super().__init__(axis=axis)

        def _predict(self, X):
            jumps = np.abs(np.diff(X[:, 0]))
            return np.flatnonzero(jumps > self.threshold) + 1


    X = np.array([0.0, 0.5, 4.0, 3.5, 0.0, 0.0])
    X_predict = np.array([0.0, 4.0, 4.5, 5.0])
    check_segmenter(JumpSegmenter(), X, X_predict=X_predict)

The checker uses scikit-learn's cloning and fitted-state APIs with TSSEG's
series conventions. Change points are sorted internal indices. State labels
have one entry per time point. Some checks in
`scikit-learn's estimator suite <https://scikit-learn.org/stable/modules/generated/sklearn.utils.estimator_checks.check_estimator.html>`_
assume a table of independent samples, a ``n_features_in_`` attribute or a
prediction for each input row. For numerical and detection quality checks
see :doc:`integration_policy`.

.. autofunction:: tsseg.testing.check_segmenter

In-repository checks
^^^^^^^^^^^^^^^^^^^^

The generic checks are organised into seven modules:

``test_common.py`` – **Estimator contract** (scikit-learn style)
    Verifies the generic API contract that every ``BaseSegmenter`` must honour:

    * ``get_params`` / ``set_params`` round-trip
    * ``clone`` produces an equivalent, independent estimator
    * ``fit`` returns ``self``
    * ``is_fitted`` lifecycle (``False`` → ``True``)
    * ``NotFittedError`` when predicting before fitting
    * ``reset`` clears fitted state
    * ``repr`` does not crash
    * Pickle round-trip (unless ``cant_pickle=True``)

``test_public_contract.py`` – **Public contract check**
    Every detector passes :func:`tsseg.testing.check_segmenter`, the check
    offered for third-party segmenters.

``test_tags.py`` – **Tag contract**
    Ensures every algorithm declares valid metadata:

    * ``returns_dense`` (bool), ``detector_type`` (known value)
    * At least one ``capability:*`` tag is ``True``
    * ``returns_dense`` is consistent with ``detector_type``

``test_predict.py`` – **Prediction output contract**
    Validates that ``fit_predict`` output conforms to declared tags:

    * Change-point detectors (``returns_dense=True``): 1-D strictly increasing
      array of indices in ``[1, N - 1]``
    * State detectors: array of integer labels of length ``N``
    * ``fit_predict(X)`` equals ``fit(X); predict(X)`` for deterministic algorithms
    * Repeated calls produce identical results (determinism check)
    * Both univariate and multivariate inputs are exercised

``test_input_validation.py`` – **Robustness**
    Checks that detectors raise clear errors on bad inputs:

    * Invalid types (lists, strings), empty arrays
    * Multivariate data when ``capability:multivariate`` is ``False``
    * NaN values when ``capability:missing_values`` is ``False``
    * ``pd.Series`` and ``pd.DataFrame`` are accepted

``test_docstrings.py`` – **Docstring contract**
    The ``Parameters`` section of the class docstring lists exactly the
    constructor parameters, and the defaults it states are the actual ones.

``test_guided_no_change_point.py`` – **Guided mode**
    ``apply_supervision`` (in ``conftest.py``) sets the count of every
    detector tagged ``capability:semi_supervised``, and a guidance without
    any change point (``n_cps=0``, ``n_segments=1``, ``n_states=1``) passes
    the parameter validation; the module lists the detectors that still
    refuse it as expected failures.

Running a single algorithm:

.. code-block:: bash

    pytest tests/algorithms/ -k PeltDetector -v

Running only the fast contract checks (no fit/predict):

.. code-block:: bash

    pytest tests/algorithms/test_tags.py tests/algorithms/test_docstrings.py -v

If your algorithm requires non-default constructor arguments or optional
dependencies, add an entry to ``ALGORITHM_OVERRIDES`` in
``tests/algorithms/conftest.py``. If it has a guided mode and takes the number
of change points, segments or states under a new parameter name, add the name
to ``SUPERVISION_PARAMS`` in ``tsseg/algorithms/utils.py`` (read by
``set_supervision``). ``tests/README.md`` describes these helpers.

A detector with optional dependencies lists their top-level modules in its
``python_dependencies`` tag; ``BaseSegmenter.__init__`` checks them at
construction. Its module must import without them
(``tests/test_optional_dependencies.py`` checks it): import them inside the
methods that use them, and move code that needs them at definition time
(numba kernels, ``torch.nn.Module`` subclasses) to a private sub-module. A
module installed by an extra not yet in ``EXTRAS``
(``tsseg/algorithms/_dependencies.py``) is added there, so that the error
message names the extra.

The page of the detector, ``docs/detectors/<name>.rst``, ends with an "API
reference" section that holds ``.. autoclass:: tsseg.algorithms.<Name>Detector``.
The documentation build fails when a public class or function has no entry.

Reproduction tests
^^^^^^^^^^^^^^^^^^

Tests that reproduce a published result live in ``tests/reproduction/``.
They run a detector on a dataset used by the publication of its method,
downloaded on demand from the original source and pinned by its SHA-256
digest. They are marked ``reproduction`` and deselected by default, so they
do not run in CI; each one has a fast synthetic counterpart that does.

.. code-block:: bash

    pytest -m reproduction

The protocol (data helper, reference values, tolerances) is described in
``tests/reproduction/README.md``.

Documentation
-------------

The documentation is built with Sphinx (``pip install -e .[docs]``).
``make docs`` runs the same build as the docs job of the CI, where any
warning is an error, and writes the HTML pages to ``docs/_build/html``:

.. code-block:: bash

    make docs
    make docs DOCS_BUILD_DIR=/tmp/tsseg-docs   # another output directory

It rereads every source file (``-E``), so that a rebuild in an existing
directory reports the warnings of unchanged files, as the fresh CI build does.

The notebooks of ``examples/notebooks`` are stored with their outputs, so that
they can be read on GitHub. ``tests/test_notebooks.py`` runs their code and
fails when they print something else than the stored text. Run them again after
such a change, in an environment that contains only tsseg and these tools:

.. code-block:: bash

    pip install . matplotlib nbconvert ipykernel
    jupyter nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.record_timing=False examples/notebooks/*.ipynb

Colab installs the latest release from PyPI, and so does Binder, from
``.binder/requirements.txt``. A notebook can only use what that release
contains.

Packaging
---------

CI builds a source distribution and its wheel from one Git export. The
installed-package jobs download the pair and install each file in a separate
virtual environment outside the checkout. They verify the import location and
artifact digest, run ``pip check``, check the base imports and bundled MoCap
trials, and execute the getting-started examples. On a ``v*`` tag, the PyPI
job still builds its own distributions in a separate checkout.

GitHub shows the citation of ``CITATION.cff``. Zenodo, which can archive each
GitHub release under a DOI, reads ``.zenodo.json`` instead. Change the title, the
authors, the summary or the keywords in both files; ``tests/test_citation.py``
compares them, and checks the version and the license against
``pyproject.toml``. While ``pyproject.toml`` carries a development version,
``CITATION.cff`` names the release before it.

Setuptools can include git-ignored folders it finds under ``tsseg*`` in
a working copy. Build from an export of the intended commit. Run the
following commands in that commit's checkout with ``build`` installed.

.. code-block:: bash

    scratch=$(mktemp -d)
    mkdir "$scratch/source"
    git archive HEAD | tar -x -C "$scratch/source"
    python -m build --outdir "$scratch/dist" "$scratch/source"
    python .github/scripts/smoke_install.py "$scratch/dist" --dependencies current
    python .github/scripts/smoke_install.py "$scratch/dist" --dependencies minimum

The script uses the invoking Python version for both virtual environments.
The minimum profile pins the five direct dependencies in
``.github/constraints/installed-minimum.txt`` for CPython 3.10 through 3.14.
Use the current profile to test pip's unconstrained resolution for that
interpreter.

Between two releases, ``main`` carries a development version such as
``0.6.0.dev1``, in ``pyproject.toml`` and ``tsseg/__init__.py``. Code installed
from a commit then never reports the version of a published release. The number
after ``dev`` changes only when a commit needs to be told apart from an earlier
one; a development version is not tagged or published. ``CITATION.cff`` keeps
the last release.

Besides the code, the wheel carries the data files that
``[tool.setuptools.package-data]`` selects in ``pyproject.toml``: the MoCap
trials of ``tsseg/data`` and the license file of each vendored component.
README files and MATLAB files stay out. ``tests/test_packaging.py`` checks
that every license file under ``tsseg/`` is selected.

.. _license-of-each-file:

License of each file
^^^^^^^^^^^^^^^^^^^^

Every Python file starts with the license of its code. For code written for
tsseg:

.. code-block:: python

    # SPDX-License-Identifier: AGPL-3.0-only

A directory that adapts code published elsewhere adds the license of that code,
for example ``AGPL-3.0-only AND MIT``. It keeps the original notices and a
``LICENSE`` file, and is listed in the table of third-party components of the
README and in ``THIRD_PARTY`` of ``tests/test_provenance.py``.

``tests/test_provenance.py`` fails when a file has no such line or names the wrong
license, when a third-party license is not compatible with the AGPL, when a
copyright notice appears outside the declared directories, or when a data table
has no stated source. Code published without a license cannot be added.
