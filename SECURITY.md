# Security policy

## Supported versions

Security fixes target the latest stable release of tsseg published on
[PyPI](https://pypi.org/project/tsseg/). Older releases do not have a separate
security maintenance branch; please upgrade to the latest release. Development
versions on `main` may contain fixes that have not yet been released.

## Report a vulnerability

Email Félix Chavelli at
[felix.chavelli@inria.fr](mailto:felix.chavelli@inria.fr) with the subject
`[tsseg security]`.

Please report suspected vulnerabilities privately. Do not open a public issue
or pull request containing exploit details. Include:

- The affected tsseg version or commit, Python version, operating system, and
  relevant optional dependencies.
- A description of the vulnerability, its potential impact, and the conditions
  required to trigger it.
- A minimal reproducer or proof of concept, using synthetic data where possible.
- Any suggested mitigation and your preferred contact details for follow-up.

Do not include credentials, personal information, or confidential datasets.
The maintainer will assess the report and coordinate any fix and public
disclosure with the reporter. Response and release times depend on maintainer
availability; there is no guaranteed response time or paid support commitment.

For ordinary bugs or installation and usage questions, use the public channels
listed in [Support](SUPPORT.md). For a vulnerability confined to an upstream
dependency, use that project's security reporting process and mention privately
if tsseg is also affected.
