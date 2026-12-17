"""Run a CI test selection and require its tests to complete without skips."""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tests", nargs="+", help="pytest files or node IDs")
    args = parser.parse_args()

    with TemporaryDirectory(prefix="tsseg-pytest-") as directory:
        report = Path(directory) / "pytest.xml"
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "-ra",
                "--tb=short",
                "--strict-markers",
                "-o",
                "addopts=",
                "-o",
                "xfail_strict=true",
                "--junitxml",
                str(report),
                *args.tests,
            ],
            env={**os.environ, "PYTEST_ADDOPTS": ""},
            check=False,
        )
        if result.returncode != 0:
            sys.exit(f"Required pytest process exited with status {result.returncode}.")
        cases = ElementTree.parse(report).findall(".//testcase")

    if not cases:
        sys.exit("Required pytest selection ran no tests.")
    skipped = [case for case in cases if case.find("skipped") is not None]
    if skipped:
        sys.exit(f"{len(skipped)} required pytest cases skipped or xfailed.")
    print(f"All {len(cases)} required pytest cases passed.")


if __name__ == "__main__":
    main()
