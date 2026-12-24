# Contributing to tsseg

Bug reports, documentation improvements, fixes, and new detectors are welcome.
All participants are expected to follow the [Code of Conduct](CODE_OF_CONDUCT.md).
For usage questions, see [Support](SUPPORT.md). Report security vulnerabilities
privately using the [security policy](SECURITY.md).

## Before you start

- Search the [existing issues](https://github.com/fchavelli/tsseg/issues) and
  [pull requests](https://github.com/fchavelli/tsseg/pulls) for related work.
- Use the bug report form for unexpected behavior and the feature request form
  for proposed improvements. Discuss a new detector, dependency, or public API
  change in an issue before investing in a large implementation.
- Keep each pull request focused on one change. Documentation-only
  contributions are welcome.

## Development setup

Fork the repository on GitHub, clone your fork, and create a dedicated branch.
From the repository root, with Python 3.10 or newer:

```bash
git switch -c fix/short-description
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -e ".[dev,docs]"
```

Install the optional extras needed by the detector you are working on; the
[installation guide](https://fchavelli.github.io/tsseg/guides/installation.html)
lists them. The [development guide](https://fchavelli.github.io/tsseg/guides/contributing.html)
also covers the full environment, conda, the CI dependency set, and packaging.

## Make and check your change

Write code, docstrings, documentation, commits, and pull requests in English.
Follow the existing style and use NumPy-style docstrings for public APIs.

```bash
make lint
make typecheck
make test-fast
make test PYTEST_ARGS="tests/algorithms -k PeltDetector"
make docs DOCS_BUILD_DIR=/tmp/tsseg-docs
```

`make test-fast` leaves out the tests marked `slow` and takes a few minutes.
It does not run the detectors that are slow to train or compile, so also run
the tests of the detectors you changed, slow ones included: replace
`PeltDetector` in the selection above. The full suite (`make test`) takes about
an hour, and the CI runs it on every pull request that changes code. Tests
requiring unavailable optional dependencies are skipped. Reproduction tests
download data and run separately with `python -m pytest -m reproduction`.

Add a regression test for a bug fix and appropriate tests for new behavior.
Mark a test `@pytest.mark.slow` when it takes more than a second or so.

For documentation-only changes, run the documentation build and lint checks.
Record user-visible changes under **Unreleased** in `docs/changelog.rst`.

When adding a detector, follow the
[detector and test requirements](https://fchavelli.github.io/tsseg/guides/contributing.html#algorithm-test-suite):
use the common estimator interface, export it in `tsseg.algorithms.__all__`,
run `make catalog`, document its parameters and dependencies, and add its
documentation page.
Document the origin of any adapted or vendored implementation and preserve its
license and attribution notices. Only contribute third-party code with a
license compatible with the project. Each Python file starts with
[a line that names its license](https://fchavelli.github.io/tsseg/guides/contributing.html#license-of-each-file).

## Submit a pull request

Open the pull request against `main`. Explain the problem, resulting behavior,
and checks you ran, and link the related issue when there is one. For numerical
changes, describe any effect on detector outputs or evaluation scores.

Use a short Conventional Commit title, such as `fix(pelt): handle constant
series` or `docs: clarify installation`. Maintainers review changes and may
request revisions before merging; pull requests are normally squash-merged.
Contributions are distributed under the existing
[AGPL-3.0-only project license](LICENSE), with third-party components retaining
their own licenses. Cite tsseg in research using [CITATION.cff](CITATION.cff).
