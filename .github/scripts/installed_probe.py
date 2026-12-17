"""Exercise the documented base install from an isolated Python process."""

import hashlib
import json
import platform
import re
import sys
import sysconfig
from importlib.metadata import distribution, version
from importlib.util import find_spec
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CORE = ("numpy", "pandas", "scipy", "scikit-learn", "statsmodels")


def check_examples() -> None:
    guide = ROOT / "docs" / "guides" / "getting-started.md"
    text = guide.read_text(encoding="utf-8")
    blocks = re.findall(r"^```python\n(.*?)^```$", text, re.MULTILINE | re.DOTALL)
    assert len(blocks) == 3, "Expected the PELT, HMM and guided quick-start examples"
    pelt, hmm, guided = blocks
    scope = {}

    exec(compile(pelt, str(guide), "exec"), scope)
    np.testing.assert_array_equal(scope["change_points"], [200, 350])
    exec(compile(hmm, str(guide), "exec"), scope)
    assert scope["states"].shape == (len(scope["series"]),)
    assert np.issubdtype(scope["states"].dtype, np.integer)
    exec(compile(guided, str(guide), "exec"), scope)
    np.testing.assert_array_equal(scope["change_points"], [200, 350])
    assert scope["states"].shape == (len(scope["series"]),)
    assert len(np.unique(scope["states"])) == 3


def main(artifact: Path) -> None:
    assert sys.flags.isolated and sys.prefix != sys.base_prefix
    assert not Path.cwd().resolve().is_relative_to(ROOT)

    import tsseg

    expected = Path(sysconfig.get_path("purelib")) / "tsseg" / "__init__.py"
    installed = Path(tsseg.__file__).resolve()
    assert installed == expected.resolve(), f"tsseg imported from {installed}"
    metadata = distribution("tsseg")
    assert tsseg.__version__ == metadata.version
    direct_url = metadata.read_text("direct_url.json")
    assert direct_url is not None, "tsseg must be installed from a local archive"
    archive = json.loads(direct_url)["archive_info"]
    digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
    assert (
        archive.get("hashes", {}).get("sha256") == digest
        or archive.get("hash") == f"sha256={digest}"
    ), f"Installed archive does not match {artifact}"
    print(platform.platform(), "Python", platform.python_version())
    print(f"Imported {installed} from {artifact.name} (sha256 {digest})")
    print("Core dependencies:", ", ".join(f"{name}=={version(name)}" for name in CORE))

    assert "tsseg.algorithms" not in sys.modules
    for extra in ("pooch", "numba", "aeon", "torch", "tensorflow"):
        assert find_spec(extra) is None, f"{extra} is present in the base install"

    exported = {}
    exec("from tsseg.algorithms import *", exported)
    try:
        exported["ClapDetector"]()
    except ModuleNotFoundError as exc:
        assert "tsseg[accelerators,aeon]" in str(exc), str(exc)
    else:
        raise AssertionError("ClapDetector accepted an install without its extras")

    from tsseg.algorithms.utils import extract_cps
    from tsseg.metrics import Covering

    for trial in range(9):
        values, labels = tsseg.load_mocap(trial=trial)
        assert values.shape == (len(labels), 4)
        assert np.issubdtype(labels.dtype, np.integer)
    values, labels = tsseg.load_mocap(trial=0)
    assert values.shape == (4579, 4)
    reference = extract_cps(labels)
    np.testing.assert_array_equal(reference, [588, 1200, 2006, 2530, 3282, 4048])
    score = Covering().compute(reference, reference, n_timepoints=len(labels))
    assert score["score"] == 1
    check_examples()
    print("Installed imports, MoCap trials, metric and quick-start examples passed.")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
