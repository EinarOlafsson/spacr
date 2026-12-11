"""A declared floor must not admit a compiled wheel built against NumPy 1.x.

THE DEFECT (issue 191, item 709). spaCR 1.5.1.8 allowed numpy up to 3.0 while
its floors on several compiled packages still admitted releases built against
NumPy 1.x. pip keeps an installed package that satisfies the floor, so an
existing environment that gained NumPy 2 (from any other package) printed
"A module that was compiled using NumPy 1.x cannot be run in NumPy 2.x" while
importing opencv, fastremap, bottleneck, numexpr, pyarrow, ... The CI floor job
installs the floors under numpy 1.26.4, so it could never see it, and the fast
job installs the newest of everything, so it never met an old wheel either.

WHAT THIS PINS. ``FIRST_NUMPY2_SAFE`` is, per compiled dependency, the oldest
release that imports under NumPy 2.4 (measured 2026-12-10 in throwaway
Python 3.12 venvs with numpy 2.4.6 forced; the pip resolver refuses a few older
releases on its own, those are not listed). The static test fails when a floor
in setup.py sits below it. The runtime test imports each of those packages in
a fresh interpreter whenever NumPy 2 is installed and fails if the NumPy-1
banner is printed, so the newest-versions job also guards the list.
"""
from __future__ import annotations

import ast
import importlib.metadata
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version

SETUP = Path(__file__).resolve().parents[1] / "setup.py"

#: distribution -> (first release safe under numpy 2, import name)
FIRST_NUMPY2_SAFE = {
    "opencv-python-headless": ("4.10.0.84", "cv2"),
    "fastremap": ("1.14.2", "fastremap"),
    "bottleneck": ("1.4.0", "bottleneck"),
    "numexpr": ("2.10.0", "numexpr"),
    "tables": ("3.10.1", "tables"),
    "h5py": ("3.11", "h5py"),
    "catboost": ("1.2.8", "catboost"),
    "scikit-image": ("0.23.2", "skimage"),
    "pyarrow": ("16.0.0", "pyarrow"),
}

#: Environments where numpy 2 is installable (not Intel macOS on Python < 3.13,
#: whose numpy is capped below 2 by setup.py, so an old wheel is correct there).
ENVIRONMENTS = [
    {"python_version": v, "python_full_version": v + ".0", "sys_platform": p,
     "platform_machine": m, "platform_system": s, "os_name": o,
     "implementation_name": "cpython", "platform_release": r,
     "platform_python_implementation": "CPython", "platform_version": ""}
    for v in ("3.11", "3.12", "3.13")
    for p, m, s, o, r in (("linux", "x86_64", "Linux", "posix", ""),
                          ("win32", "AMD64", "Windows", "nt", "10"),
                          ("darwin", "arm64", "Darwin", "posix", "24.0.0"))
]


def _declared_requirements():
    tree = ast.parse(SETUP.read_text(encoding="utf-8"))
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            try:
                found.append(Requirement(node.value))
            except Exception:
                continue
    return found


def _floor(requirement):
    bounds = [Version(c.version) for c in requirement.specifier if c.operator in (">=", "==", "~=")]
    return max(bounds) if bounds else None


def test_every_compiled_floor_is_built_for_numpy_2():
    """Each declared floor on a compiled package is at or above its first numpy-2 release."""
    too_low = []
    seen = set()
    for requirement in _declared_requirements():
        name = canonicalize_name(requirement.name)
        if name not in FIRST_NUMPY2_SAFE:
            continue
        if requirement.marker is not None and not any(
                requirement.marker.evaluate(env) for env in ENVIRONMENTS):
            continue
        seen.add(name)
        first = Version(FIRST_NUMPY2_SAFE[name][0])
        floor = _floor(requirement)
        if floor is None or floor < first:
            too_low.append(f"{requirement}: floor {floor}, first numpy-2 release {first}")
    assert not too_low, (
        "floors that still admit a wheel built against NumPy 1.x: " + "; ".join(too_low))
    # tables, h5py, catboost etc. may legitimately be absent from a profile, but
    # the core compiled ones must be present or this guard checks nothing.
    assert {"opencv-python-headless", "fastremap", "bottleneck", "numexpr",
            "tables", "scikit-image"} <= seen


@pytest.mark.parametrize("distribution", sorted(FIRST_NUMPY2_SAFE))
def test_an_installed_compiled_dependency_imports_cleanly_under_numpy_2(distribution):
    """Import it in a fresh interpreter; the NumPy-1 banner on stderr is a failure."""
    import numpy

    if int(numpy.__version__.split(".")[0]) < 2:
        pytest.skip("numpy 1 installed: the NumPy-1 ABI banner cannot appear")
    first, module = FIRST_NUMPY2_SAFE[distribution]
    try:
        installed = importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        pytest.skip(f"{distribution} is not installed in this profile")
    if importlib.util.find_spec(module) is None:
        pytest.skip(f"{module} is not importable here")
    result = subprocess.run([sys.executable, "-I", "-c", f"import {module}"],
                            capture_output=True, text=True, timeout=300)
    assert "compiled using NumPy 1.x" not in result.stderr and result.returncode == 0, (
        f"{distribution} {installed} fails under numpy {numpy.__version__}: "
        f"{result.stderr[-600:]} (upgrade it: pip install -U '{distribution}>={first}')")
