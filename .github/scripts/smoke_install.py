"""Install and test each package archive in its own external virtualenv."""

import argparse
import hashlib
import os
import subprocess
import tempfile
import venv
from pathlib import Path

GITHUB_DIR = Path(__file__).resolve().parents[1]


def smoke_install(artifact: Path, constraints: list[str]) -> None:
    print(f"Testing {artifact.name}", flush=True)
    with tempfile.TemporaryDirectory(prefix="tsseg-install-") as temp_dir:
        work = Path(temp_dir).resolve()
        if work.is_relative_to(GITHUB_DIR.parent):
            raise ValueError(
                f"Temporary directory must be outside the checkout: {work}"
            )

        environment = work / "venv"
        venv.create(environment, with_pip=True)
        executable = "Scripts/python.exe" if os.name == "nt" else "bin/python"
        python = [str(environment / executable), "-I"]
        # Older pip versions only record a hash in direct_url.json when the
        # archive URL specifies one. Make pip verify the digest during install.
        digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
        subprocess.run(
            [
                *python,
                "-m",
                "pip",
                "--disable-pip-version-check",
                "install",
                "--only-binary=:all:",
                *constraints,
                f"{artifact.as_uri()}#sha256={digest}",
            ],
            cwd=work,
            check=True,
        )
        subprocess.run(
            [*python, "-m", "pip", "check"],
            cwd=work,
            check=True,
        )
        subprocess.run(
            [
                *python,
                str(GITHUB_DIR / "scripts" / "installed_probe.py"),
                str(artifact),
            ],
            cwd=work,
            check=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dist", type=Path, help="directory containing the wheel and sdist"
    )
    parser.add_argument(
        "--dependencies", choices=("minimum", "current"), default="current"
    )
    args = parser.parse_args()

    artifacts = []
    for pattern in ("tsseg-*.whl", "tsseg-*.tar.gz"):
        matches = sorted(args.dist.resolve().glob(pattern))
        if len(matches) != 1:
            parser.error(f"expected one {pattern} in {args.dist}, found {len(matches)}")
        artifacts.append(matches[0])

    constraints = []
    if args.dependencies == "minimum":
        constraints = ["-c", str(GITHUB_DIR / "constraints" / "installed-minimum.txt")]
    for artifact in artifacts:
        smoke_install(artifact, constraints)


if __name__ == "__main__":
    main()
