"""The packaging metadata must be self-consistent, and honest.

Three things went wrong at once in spaCR's packaging, and each one was
invisible from inside a working install:

1. ``setup.py`` ended with a module-level loop that shelled out to
   ``subprocess.run(['pip', 'install', dep])``. It ran on every build and on
   every ``pip install .``: it breaks PEP 517 isolated builds (there is no
   pip inside the isolated env), breaks every offline install, swallowed all
   failures behind ``except CalledProcessError: pass``, invoked the bare name
   ``pip`` (absent from PATH in many venv layouts), and installed an entire
   second, unused Qt binding — pyqtgraph, pyqt6, pyqt6.sip, qtpy, superqt,
   a hand-copy of cellpose's ``gui`` extra, duplicated within itself. 75
   files under ``spacr/`` import PySide6; zero import any of those five.

2. There was no ``python_requires`` anywhere, and ``pyproject.toml`` was
   three lines of build-system. On Python 3.13 ``pip install spacr``
   therefore resolved, downloaded several hundred MB, and died inside a
   *source build of numpy 1.26.4* with a compiler error — which reads to a
   user as "spaCR is broken", not "spaCR does not support 3.13 yet".

3. The classifiers claimed ``Operating System :: OS Independent``, which is
   not true: Windows-on-ARM cannot install spaCR at all, because torch has
   never published a ``win_arm64`` wheel for any version (and neither has
   ``numpy<2.0``, ``opencv-python-headless``, ``mahotas`` or ``pylibCZIrw``).

These tests pin all three shut, plus the invariants that keep the
``pyproject.toml`` / ``setup.py`` split working. They deliberately do **not**
import :mod:`spacr` — they read ``setup.py`` and ``pyproject.toml`` as data,
so they can run in a CI job with no scientific stack installed, which is
exactly the job that would otherwise hide a metadata bug behind a resolver
failure.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SETUP_PY = REPO_ROOT / "setup.py"
PYPROJECT = REPO_ROOT / "pyproject.toml"
REQUIREMENTS_TXT = REPO_ROOT / "requirements.txt"
ENVIRONMENT_YAML = REPO_ROOT / "environment.yaml"
WORKFLOWS = REPO_ROOT / ".github" / "workflows"


# ---------------------------------------------------------------------------
# Readers. No dependency on spacr, and no hard dependency on a TOML parser:
# tomllib is stdlib only from 3.11; spaCR also supports Python 3.10.
# ---------------------------------------------------------------------------

def _toml_loads(text: str):
    """Return parsed TOML, or ``None`` when no parser is available."""
    try:
        import tomllib  # Python >= 3.11
    except ModuleNotFoundError:
        try:
            import tomli as tomllib  # declared in `dev` below Python 3.11
        except ModuleNotFoundError:
            return None
    return tomllib.loads(text)


def _pyproject_text() -> str:
    return PYPROJECT.read_text(encoding="utf-8")


def _requires_python() -> str:
    """``[project].requires-python``, parser or no parser.

    The regex fallback is deliberately narrow — one scalar string on one
    line — and the assertion below makes a silent miss impossible.
    """
    data = _toml_loads(_pyproject_text())
    if data is not None:
        return data["project"]["requires-python"]
    m = re.search(r'^\s*requires-python\s*=\s*"([^"]+)"',
                  _pyproject_text(), re.MULTILINE)
    assert m, "could not find requires-python in pyproject.toml"
    return m.group(1)


def _classifiers() -> list[str]:
    data = _toml_loads(_pyproject_text())
    if data is not None:
        return list(data["project"]["classifiers"])
    block = re.search(r"^classifiers\s*=\s*\[(.*?)^\]",
                      _pyproject_text(), re.MULTILINE | re.DOTALL)
    assert block, "could not find classifiers in pyproject.toml"
    found = re.findall(r'"([^"]+)"', block.group(1))
    assert found, "classifiers block parsed as empty"
    return found


def _dynamic_fields() -> list[str]:
    data = _toml_loads(_pyproject_text())
    if data is not None:
        return list(data["project"].get("dynamic", []))
    block = re.search(r"^dynamic\s*=\s*\[(.*?)^\]",
                      _pyproject_text(), re.MULTILINE | re.DOTALL)
    assert block, "could not find dynamic in pyproject.toml"
    return re.findall(r'"([^"]+)"', block.group(1))


def _setup_tree() -> ast.Module:
    return ast.parse(SETUP_PY.read_text(encoding="utf-8"))


def _setup_kwarg_node(name: str):
    """The AST node for one ``setup(...)`` keyword, or ``None``."""
    for node in ast.walk(_setup_tree()):
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "setup":
            for kw in node.keywords:
                if kw.arg == name:
                    return kw.value
    return None


def _literal_kwarg(name: str):
    """Pull one keyword out of the ``setup(...)`` call, without executing it.

    ``install_requires=dependencies`` passes a *name*, not a literal, so a
    bare ``literal_eval`` is not enough; module-level list/dict assignments
    are resolved by hand.
    """
    node = _setup_kwarg_node(name)
    if node is None:
        return None
    if isinstance(node, ast.Name):
        for stmt in _setup_tree().body:
            if isinstance(stmt, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == node.id for t in stmt.targets
            ):
                return ast.literal_eval(stmt.value)
        pytest.fail(f"setup({name}=...) refers to {node.id!r}, which is not a "
                    f"module-level literal")
    return ast.literal_eval(node)


def _core_dependencies() -> list[str]:
    """The module-level ``dependencies = [...]`` list in setup.py."""
    for node in _setup_tree().body:
        if isinstance(node, ast.Assign):
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if "dependencies" in targets:
                return list(ast.literal_eval(node.value))
    pytest.fail("could not find the `dependencies` list in setup.py")


def _extras() -> dict[str, list[str]]:
    extras = _literal_kwarg("extras_require")
    assert extras, "setup(extras_require=...) not found"
    return {k: list(v) for k, v in extras.items()}


def _name_of(requirement: str) -> str:
    """PEP 503 normalised project name of a requirement string."""
    from packaging.requirements import Requirement
    return re.sub(r"[-_.]+", "-", Requirement(requirement).name).lower()


# ---------------------------------------------------------------------------
# 1. requires-python exists, and says what we can defend
# ---------------------------------------------------------------------------

def test_pyproject_declares_requires_python():
    """Without this, pip cannot decline early and the user meets a compiler."""
    spec = _requires_python()
    assert spec.strip(), "requires-python is empty"


def test_requires_python_admits_311_through_315_except_3141():
    """The supported range is evidence-bounded, in both directions.

    Floor 3.11 from spaCR 1.6.0.0 (maintainer decisions, 2026-12-03). Python
    3.9 reached end of life in October 2025, and spacr.store and the OME-Zarr
    paths need zarr 3, which installs only on Python 3.11+, so 3.9 and 3.10
    moved to the ``unsupported`` list. Until then each was a supported floor
    with its own blocking CI cell.

    Ceiling <3.16: Python 3.15 has a dedicated installed-environment CI
    cell and an interpreter-scoped Qt requirement. Older interpreters keep
    their binding exclusion; macOS keeps its accessibility guard. Python
    3.14.1 remains excluded by torchvision's package metadata.

    This test used to be called
    ``test_requires_python_admits_310_through_312_and_nothing_else`` and it
    asserted the opposite of what it asserts now: that 3.13 was **not**
    admitted. That was correct while ``numpy>=1.26.4,<2.0`` admitted only
    1.26.4 (cp39-cp312 wheels) and while mahotas — which has never published a
    cp313 wheel at any version — was a core dependency. Both facts changed on
    2026-07-27: numpy is ``>=1.26.4,<3.0``, mahotas moved to the ``zernike``
    extra and torchcam (which declares ``numpy<2.0.0``) moved to
    ``attribution``. 3.13 therefore moved from the ``unsupported`` list to the
    ``supported`` one, and ``.github/workflows/compat-matrix.yml`` grew a real
    3.13 install cell in place of the job that asserted 3.13 was refused.
    """
    from packaging.specifiers import SpecifierSet
    from packaging.version import Version

    spec = SpecifierSet(_requires_python())
    supported = ["3.11", "3.12", "3.13", "3.14", "3.15"]
    unsupported = ["3.7", "3.8", "3.9", "3.10", "3.14.1", "3.16"]

    for v in supported:
        version = Version(v if v.count(".") == 2 else v + ".0")
        assert spec.contains(version), \
            f"requires-python {spec} excludes {v}, which CI runs and the classifiers claim"
    for v in unsupported:
        version = Version(v if v.count(".") == 2 else v + ".0")
        assert not spec.contains(version), \
            (f"requires-python {spec} admits {v}. If that is intentional, add the "
             f"classifier and the CI cell in the same commit — an untested claim "
             f"is how the 3.13 numpy compiler error reached users.")


def test_python_classifiers_match_requires_python_exactly():
    """A classifier is a claim of support. It may not outrun requires-python."""
    from packaging.specifiers import SpecifierSet
    from packaging.version import Version

    spec = SpecifierSet(_requires_python())
    claimed = sorted(
        c.rsplit("::", 1)[1].strip()
        for c in _classifiers()
        if c.startswith("Programming Language :: Python :: ")
        and re.fullmatch(r"\s*3\.\d+\s*", c.rsplit("::", 1)[1])
    )
    admitted = sorted(
        v for v in (
            "3.7", "3.8", "3.9", "3.10", "3.11", "3.12", "3.13", "3.14",
            "3.15",
        )
        if spec.contains(Version(v + ".0"))
    )
    assert claimed == admitted, (
        f"classifiers claim {claimed} but requires-python {spec} admits {admitted}"
    )


def test_no_os_independent_classifier():
    """It was never true, and Windows-on-ARM makes it demonstrably false."""
    assert "Operating System :: OS Independent" not in _classifiers(), (
        "`OS Independent` is back. torch has never published a win_arm64 wheel "
        "for any version, so Windows-on-ARM cannot install spaCR at all. Name "
        "the three operating systems CI exercises instead."
    )


def test_operating_system_classifiers_are_named_explicitly():
    cls = _classifiers()
    for expected in (
        "Operating System :: POSIX :: Linux",
        "Operating System :: MacOS",
        "Operating System :: Microsoft :: Windows",
    ):
        assert expected in cls, f"missing OS classifier: {expected}"


def test_the_package_declares_both_prospective_and_retained_licenses():
    """The distribution contains differently scoped material, not a BSD alternative."""
    expression = "LicenseRef-spaCR-BSD-3-Clause-Additional-Terms AND BSD-3-Clause"
    data = _toml_loads(_pyproject_text())
    if data is not None:
        assert data["project"]["license"] == expression
        assert data["project"]["license-files"] == ["LICENSE", "LICENSE-BSD-3-Clause"]
    else:
        assert re.search(r'^license\s*=\s*"' + re.escape(expression) + '"',
                         _pyproject_text(), re.MULTILINE)
        assert re.search(r'^license-files\s*=\s*\[\s*"LICENSE"\s*,\s*"LICENSE-BSD-3-Clause"\s*\]',
                         _pyproject_text(), re.MULTILINE)
    assert not [c for c in _classifiers() if c.startswith("License ::")]

    current = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
    assert current.startswith("BSD 3-Clause with additional terms\n")
    assert "not the standard BSD 3-Clause License" in current
    assert "SPDX-License-Identifier: LicenseRef-spaCR-BSD-3-Clause-Additional-Terms" in current
    assert "Commercial use of the covered material is not permitted without separate" in current
    assert '"AS IS", WITHOUT WARRANTY OF ANY KIND' in current
    assert "ARE NOT LIABLE FOR CLAIMS, DAMAGES OR OTHER LIABILITY" in current
    assert "TO THE EXTENT PERMITTED BY APPLICABLE LAW" in current
    assert "does not override obligations for GPL-covered" in current
    assert "subject to the noncommercial scope and permissions above" in current
    assert "Redistributions of source code must retain" in current
    assert "Redistributions in binary form must reproduce" in current
    assert "Neither the name of the copyright holder" in current
    assert "These conditions grant no commercial permission" in current
    assert "new original spaCR material first distributed" in current
    assert "spaCR Agreement version 4.4" in current
    assert "previously BSD-licensed material" in current
    assert "withdraw permissions already granted" in current
    assert "third-party" in current
    legacy = (REPO_ROOT / "LICENSE-BSD-3-Clause").read_text(encoding="utf-8")
    assert legacy.startswith("BSD 3-Clause License")
    assert "Redistributions of source code must retain" in legacy
    assert "Redistributions in binary form must reproduce" in legacy
    assert "Neither the name of the copyright holder" in legacy
    assert "AS IS" in legacy and "NO EVENT SHALL" in legacy


def test_repository_metadata_links_the_scoped_license_without_a_bsd_or_choice():
    zenodo = json.loads((REPO_ROOT / ".zenodo.json").read_text(encoding="utf-8"))
    assert zenodo["license"] == "other-nc"
    assert "BSD 3-Clause with additional terms" in zenodo["description"]
    assert "commercial use requires separate written permission" in zenodo["description"]
    assert "BSD" in zenodo["description"]
    assert "source-available" in zenodo["description"]
    citation = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert re.search(r"^license-url:.*LICENSE", citation, re.MULTILINE)
    assert not re.search(r"^license:", citation, re.MULTILINE)
    assert "BSD" in citation and "source-available" in citation


def test_the_in_app_policy_keeps_commercial_permission_and_existing_rights_explicit():
    from spacr.qt import terms

    assert terms.LICENSE_NAME == "BSD 3-Clause with additional terms"
    assert terms.LICENSE_URL.endswith("/nightly/LICENSE")
    clauses = {point.split(" ", 1)[0]: point for point in terms.TERMS}
    assert "New original spaCR material" in clauses["2.1"]
    assert "4.4" in clauses["2.1"] and "not OSI-approved open source" in clauses["2.1"]
    assert "noncommercial restrictions" in clauses["2.1"]
    assert "not the standard BSD 3-Clause License" in clauses["2.1"]
    assert "Noncommercial use, copying, modification and distribution" in clauses["2.2"]
    assert "without a fee, account approval or material-transfer agreement" in clauses["2.2"]
    assert "Commercial use requires separate written permission" in clauses["2.3"]
    assert "commercial advantage or monetary compensation" in clauses["2.3"]
    assert "Organizational status alone creates no exception" in clauses["2.3"]
    assert "olafsson@med.umich.com" in clauses["2.3"]
    assert "including commercial permissions" in clauses["2.4"]
    assert "does not withdraw earlier grants" in clauses["2.4"]
    assert "Third-party" in clauses["2.5"] and "their own licences" in clauses["2.5"]
    assert "no noncommercial restriction" not in terms.terms_text("en").lower()


def test_the_terms_version_is_bumped_whenever_the_agreement_changes():
    """A profile re-accepts when the DOCUMENT changes, not when wording does.

    4.0 was the relicence: the noncommercial restriction a profile accepted
    under 3.0 was gone, so 3.0 profiles were asked again.

    4.1 is the governing-language clause, Section 11.4, added on 2026-09-02
    when the agreement began being presented in nine languages. That is a TERM
    of the agreement -- it says a translation is a convenience and the English
    governs -- rather than a note about it, so it is in the document and 4.0
    profiles are asked again too.

    4.2 is Section 5.6, AUTOMATIC ERROR REPORTS, added on 2026-09-19 when
    issue reporting set to 'always' began filing reports without a preview
    and 'always' became the default. 5.1 and 5.5 had said nothing was sent
    automatically and that Diagnostic Data was not published, so 4.1
    profiles are asked again.

    4.3 rewrites Sections 5 and 6 for anonymised reports and spaCR AI
    through spaCR's relay, with no GitHub account required. A user's own
    assistant instead uses its vendor's service, so 4.2 profiles are asked
    again before accepting these changed disclosures.

    4.4 adds prospective noncommercial licensing while preserving existing
    BSD grants and third-party rights; 4.3 acceptance cannot carry forward.

    4.5 identifies the same restrictions under a BSD-first custom licence name;
    4.4 acceptance is preserved and the revised identity needs re-acceptance.

    Pinned rather than asserted-nonempty so a bump is deliberate: whoever
    changes the agreement updates this line in the same commit and says which
    clause moved.
    """
    from spacr.qt import terms

    assert terms.TERMS_VERSION == "4.5"
    assert any(clause.startswith("11.4 LANGUAGE.") for clause in terms.TERMS), (
        "4.1 is defined by the governing-language clause; it is missing")
    assert any(clause.startswith(
                   "5.6 ANONYMISED ERROR REPORTS ARE ON BY DEFAULT.")
               and "You need no GitHub account." in clause
               for clause in terms.TERMS), (
        "4.3 requires the anonymised-report and relay-account disclosure")
    assert any(clause.startswith("6.1 spaCR AI (free) is ON BY DEFAULT.")
               and "spaCR's relay" in clause for clause in terms.TERMS), (
        "4.3 requires the default spaCR AI and relay disclosure")
    assert any(clause.startswith(
                   "6.5 You may use Your own Claude, GPT (Codex) or Gemini assistant")
               and "they do not pass through spaCR's relay." in clause
               for clause in terms.TERMS), (
        "4.3 requires the separate user-selected assistant disclosure")


# ---------------------------------------------------------------------------
# 2. Every claimed Python version has a CI cell
# ---------------------------------------------------------------------------

def test_every_claimed_python_version_has_a_ci_cell():
    """The rule that stops this file drifting back into fiction.

    Matching is textual (the version string appears somewhere in a workflow)
    rather than a real YAML parse, because pyyaml is not a spaCR dependency
    and a false *pass* here is cheap while a false *fail* would be noise. It
    still catches the case that matters: a classifier added with no cell.
    """
    workflow_text = "\n".join(
        p.read_text(encoding="utf-8") for p in sorted(WORKFLOWS.glob("*.yml"))
    )
    assert workflow_text, f"no workflows found under {WORKFLOWS}"

    claimed = [
        c.rsplit("::", 1)[1].strip()
        for c in _classifiers()
        if c.startswith("Programming Language :: Python :: ")
        and re.fullmatch(r"\s*3\.\d+\s*", c.rsplit("::", 1)[1])
    ]
    missing = [v for v in claimed if f'"{v}"' not in workflow_text]
    assert not missing, (
        f"classifiers claim Python {missing} but no CI workflow mentions "
        f"{missing}. Add the cell in the same commit as the claim."
    )


# ---------------------------------------------------------------------------
# 3. setup.py does nothing at import
# ---------------------------------------------------------------------------

_IMPORT_PROBE = textwrap.dedent(
    r"""
    import builtins, json, os, platform, runpy, socket, subprocess, sys, urllib.request

    # On Windows the stdlib asks the shell for the OS version the first time
    # anything (setuptools included) calls platform.uname(); answer that once
    # here so only work done by setup.py itself is caught below.
    platform.uname()

    calls = []

    def _forbid(label):
        def _hook(*a, **k):
            calls.append({"call": label, "args": [repr(x)[:200] for x in a]})
            raise AssertionError(label + " called at setup.py import time")
        return _hook

    # Anything that would reach the network or the shell.
    subprocess.run = _forbid("subprocess.run")
    subprocess.call = _forbid("subprocess.call")
    subprocess.check_call = _forbid("subprocess.check_call")
    subprocess.check_output = _forbid("subprocess.check_output")
    subprocess.Popen = _forbid("subprocess.Popen")
    os.system = _forbid("os.system")
    os.execv = _forbid("os.execv")
    urllib.request.urlopen = _forbid("urllib.request.urlopen")
    socket.socket.connect = _forbid("socket.connect")
    socket.create_connection = _forbid("socket.create_connection")

    # setup() itself must not run a build; capture its keywords instead.
    import setuptools
    captured = {}

    def _fake_setup(**kwargs):
        captured.update(kwargs)

    setuptools.setup = _fake_setup

    err = None
    try:
        runpy.run_path(sys.argv[1], run_name="__main__")
    except BaseException as exc:            # noqa: BLE001 - reported, not raised
        err = "%s: %s" % (type(exc).__name__, exc)

    print("<<<PROBE>>>" + json.dumps({
        "calls": calls,
        "error": err,
        "keywords": sorted(captured),
        "extras": sorted(captured.get("extras_require", {})),
    }))
    """
)


def _run_import_probe():
    # The probe lives outside the repo so it can never be collected by
    # pytest, never be picked up by find_packages(), and never survive a
    # crashed run as an untracked file in someone's working copy.
    with tempfile.TemporaryDirectory() as tmp:
        probe = Path(tmp) / "setup_import_probe.py"
        probe.write_text(_IMPORT_PROBE, encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, str(probe), str(SETUP_PY)],
            cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=300,
        )
    marker = "<<<PROBE>>>"
    assert marker in proc.stdout, (
        "probe produced no result.\nstdout:\n" + proc.stdout
        + "\nstderr:\n" + proc.stderr
    )
    return json.loads(proc.stdout.split(marker, 1)[1].splitlines()[0])


def test_setup_py_performs_no_subprocess_or_network_work_at_import():
    """Executing setup.py must describe the package and nothing else.

    This is the regression that broke PEP 517 isolated builds and every
    offline install: a ``for dep in deps: subprocess.run(['pip', 'install',
    dep])`` loop at module scope, after the ``setup()`` call.
    """
    result = _run_import_probe()
    assert result["calls"] == [], (
        "setup.py performed shell/network work at import: "
        f"{result['calls']}"
    )
    assert result["error"] is None, (
        f"executing setup.py raised: {result['error']}"
    )
    assert "install_requires" in result["keywords"]
    assert "entry_points" in result["keywords"]


def test_setup_py_does_not_import_subprocess():
    """Cheap static twin of the test above — fails on the *intent*, not just
    the effect, so a rewritten shell-out with a different call name is still
    caught."""
    tree = _setup_tree()
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    for banned in ("subprocess", "urllib", "socket", "requests", "pip"):
        assert banned not in imported, (
            f"setup.py imports {banned!r}; a setup script must only describe "
            f"the package"
        )


def test_setup_py_contains_no_pip_install_shellout():
    """Comment lines and the module docstring are stripped first: the file
    legitimately *documents* `pip install spacr[czi]` in prose, and describing
    an install command is not the same as running one. The prose moved from
    comments into the module docstring on 2026-09-21 (the intel-Mac and
    optimal-versions tests read it there), which is why the docstring is
    removed by its exact source span rather than by a text pattern."""
    import ast

    src = SETUP_PY.read_text(encoding="utf-8")
    tree = ast.parse(src)
    first = tree.body[0] if tree.body else None
    if (isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant)
            and isinstance(first.value.value, str)):
        lines = src.splitlines(keepends=True)
        src = "".join(lines[:first.lineno - 1] + lines[first.end_lineno:])
    code = "\n".join(
        ln for ln in src.splitlines() if not ln.lstrip().startswith("#")
    )
    for pattern in ("'pip'", '"pip"', "pip install", "python -m pip"):
        assert pattern not in code, (
            f"setup.py invokes an installer again ({pattern!r}). That is what "
            f"broke PEP 517 isolated builds and every offline install."
        )


# ---------------------------------------------------------------------------
# 4. The unused Qt binding stays gone
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("banned", ["pyqt6", "qtpy", "superqt"])
def test_no_second_qt_binding_is_declared(banned):
    """spaCR uses PySide6 and none of these in any file.

    PYQTGRAPH WAS ON THIS LIST AND CAME OFF IT on 2026-08-17. It was on it
    for a true reason -- the hand-copied `gui` extra pulled it in and zero
    files imported it -- and that stopped being true when
    spacr/qt/widgets/fast_plots.py was written: the volcano, the Q-Q, the
    p-histogram, the control panel and the guide-agreement plot are all
    pyqtgraph, and the regression results panel builds all five.

    It is also not the same KIND of thing as the other three. PyQt6, qtpy and
    superqt are Qt bindings or binding shims, and two bindings in one process
    is the ABI hazard this test exists for. pyqtgraph is a plotting library
    that draws through whichever binding is already installed. Keeping it
    banned meant the dependency spaCR actually imports could not be declared,
    which is how an install ends up with PySide6, no pyqtgraph, and a
    RuntimeError out of the screen factory on every module.

    The old subprocess loop installed all four (plus pyqt6.sip), which is
    ~100 MB of second Qt binding, an ABI hazard next to PySide6, and a
    guaranteed failure on any platform where PyQt6 has no wheel.

    Extended on 2026-07-27 to cover ``requirements.txt`` as well. Until then
    this test guarded ``setup.py`` only — and the whole banned block was
    sitting in ``requirements.txt`` the entire time, untouched, because
    nothing read it. Anyone who ran ``pip install -r requirements.txt``
    (a normal thing to do, and what several CI templates do by default) got
    pyqtgraph, pyqt6, pyqt6.sip, qtpy and superqt installed next to PySide6.
    A guard that checks one of the two files that can declare a dependency is
    a guard that has a hole in it.
    """
    specs = list(_core_dependencies())
    for extra in _extras().values():
        specs.extend(extra)
    offenders = [s for s in specs if _name_of(s).startswith(banned)]
    assert not offenders, f"{banned} re-declared: {offenders}"

    for path in (SETUP_PY, REQUIREMENTS_TXT):
        if not path.exists():
            continue
        code = "\n".join(
            ln for ln in path.read_text(encoding="utf-8").splitlines()
            if not ln.lstrip().startswith("#")
        )
        assert banned not in code.lower(), (
            f"{banned} re-appeared in {path.name}"
        )


def test_requirements_txt_does_not_contradict_setup_py():
    """``requirements.txt`` must not hand-copy the dependency list.

    It used to, and the copy had gone stale in the worst possible way:
    ``cellpose>=3.0.6,<4.0`` where setup.py declares ``cellpose>=4.0,<5.0``.
    Those two cannot both be satisfied, so ``pip install -r requirements.txt``
    built an environment in which spaCR's own cellpose code cannot run, and
    installing from both files was an unsatisfiable resolve. Fourteen other
    bounds were stale in the same direction, and eight named packages that are
    now removed or moved to extras.

    The fix is structural rather than clerical: requirements.txt delegates to
    setup.py with ``-e .[dev]``, so there is exactly one dependency list in
    the repository. This test keeps it that way — any line that pins a version
    is a hand-written dependency creeping back in.
    """
    if not REQUIREMENTS_TXT.exists():
        pytest.skip("no requirements.txt")

    lines = [
        ln.strip() for ln in REQUIREMENTS_TXT.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    assert lines, "requirements.txt declares nothing at all"

    pinned = [ln for ln in lines if re.search(r"[<>=!~]=?\s*\d", ln)]
    assert not pinned, (
        "requirements.txt pins versions again: "
        f"{pinned}\nsetup.py's `dependencies` list is the single source of "
        "truth. A second copy drifts — last time it drifted to "
        "`cellpose<4.0` against setup.py's `cellpose>=4.0`, which is an "
        "unsatisfiable pair. Delegate with `-e .[dev]` instead."
    )
    assert any(ln.startswith("-e") or ln == "." for ln in lines), (
        "requirements.txt no longer delegates to setup.py. It should contain "
        "`-e .[dev]` so the two files cannot disagree."
    )


def test_environment_yaml_does_not_contradict_setup_py():
    """``environment.yaml`` must not hand-copy the dependency list either.

    Same failure as ``requirements.txt``, found separately and later: the file
    was a ``conda env export`` dump taken before the Cellpose 4 migration —
    170 lines, 140 exact ``==`` pins — and it pinned ``cellpose==3.0.11``
    against setup.py's ``cellpose>=4.0,<5.0``. spaCR's segmentation code is
    written entirely against the Cellpose 4 / SAM API, so ``conda env create
    -f environment.yaml`` produced a spaCR that could not segment, which is
    the most central thing it does. It also pinned ``python=3.9.19`` and
    ``torch==2.4.0`` (unusable by current spaCR), and ``huggingface-hub``
    and ``umap-learn`` below their declared floors.

    An exported environment is one machine's resolved state on one day, not a
    specification, so re-synchronising the pins by hand would only have reset
    the clock on the same rot. The file now delegates with ``-e .[dev]``.

    The interpreter line is the one deliberate exception: conda needs to be
    told which Python to create, and a bare range is a specification rather
    than a snapshot. It must stay inside ``requires-python``, which this test
    also checks — a conda floor *below* the package's floor would hand someone
    an environment pip then refuses to install into.
    """
    if not ENVIRONMENT_YAML.exists():
        pytest.skip("no environment.yaml")

    lines = [
        ln.strip() for ln in ENVIRONMENT_YAML.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    assert lines, "environment.yaml declares nothing at all"

    # Everything that looks like a dependency: list entries, minus the YAML
    # scalars (`name:`, `channels:`, ...) that carry no version.
    # Slice rather than `lstrip("- ")`: lstrip takes a character SET, so the
    # pip block's `- -e .[dev]` would lose its `-e` flag too and read as
    # `e .[dev]`, making the delegation check fail against a correct file.
    entries = [ln[2:].strip() for ln in lines if ln.startswith("- ")]

    exact = [e for e in entries if re.search(r"(?<![<>!~])==\s*\d", e)]
    assert not exact, (
        "environment.yaml pins exact versions again: "
        f"{exact[:10]}\nsetup.py's `dependencies` list is the single source "
        "of truth. The last hand-written copy drifted to `cellpose==3.0.11` "
        "against setup.py's `cellpose>=4.0`, which builds a spaCR that "
        "cannot segment. Delegate with `-e .[dev]` instead."
    )
    assert any(e.startswith("-e") or e == "." for e in entries), (
        "environment.yaml no longer delegates to setup.py. Its `pip:` block "
        "should contain `-e .[dev]` so the two files cannot disagree."
    )

    # The one permitted version bound, and it must not undercut the package.
    python_lines = [e for e in entries if re.match(r"python\s*[<>=]", e)]
    assert len(python_lines) == 1, (
        f"expected exactly one `python` bound in environment.yaml, got "
        f"{python_lines}"
    )
    floor = re.search(r">=\s*(\d+)\.(\d+)", python_lines[0])
    assert floor, f"environment.yaml's python bound has no floor: {python_lines[0]}"
    conda_floor = (int(floor.group(1)), int(floor.group(2)))

    requires_python = PYPROJECT.read_text(encoding="utf-8")
    pkg = re.search(r'requires-python\s*=\s*"([^"]+)"', requires_python)
    assert pkg, "pyproject.toml no longer declares requires-python"
    pkg_floor_match = re.search(r">=\s*(\d+)\.(\d+)", pkg.group(1))
    assert pkg_floor_match, f"requires-python has no floor: {pkg.group(1)}"
    pkg_floor = (int(pkg_floor_match.group(1)), int(pkg_floor_match.group(2)))

    assert conda_floor >= pkg_floor, (
        f"environment.yaml offers Python {conda_floor[0]}.{conda_floor[1]}, "
        f"below the package's own floor of {pkg_floor[0]}.{pkg_floor[1]}. "
        "conda would create an interpreter pip then refuses to install into."
    )


def test_attribution_extra_is_not_in_all():
    """``spacr[all]`` must stay installable on every supported Python.

    torchcam declares ``numpy<2.0.0`` at every release satisfying spaCR's pin,
    and no numpy satisfying that publishes a cp313 wheel. Measured in a
    throwaway CPython 3.13.14 env on 2026-07-27, ``pip install torchcam`` is a
    hard ``ResolutionImpossible``, not a slow build. Aggregating it into
    ``all`` would therefore break ``pip install spacr[all]`` on Python 3.13
    outright — reintroducing, through the extra most likely to be typed by
    someone who just wants everything, the failure that moving torchcam out of
    the core dependencies removed.
    """
    extras = _extras()
    assert "attribution" in extras, "the `attribution` extra disappeared"
    assert any(_name_of(s) == "torchcam" for s in extras["attribution"]), \
        "the `attribution` extra no longer provides torchcam"
    in_all = [s for s in extras.get("all", []) if _name_of(s) == "torchcam"]
    assert not in_all, (
        f"torchcam is in `all` ({in_all}). On Python 3.13 — which "
        "requires-python and the classifiers both claim — that makes "
        "`pip install spacr[all]` backtrack into a SOURCE BUILD of numpy "
        "1.26.4 (measured: pip reports `Would install ... numpy-1.26.4 "
        "torchcam-0.4.1`), which is the failure moving torchcam out of the "
        "core dependencies removed. Keep it in `attribution` only."
    )


def test_the_torchcam_python_313_limit_is_written_down():
    """The attribution extra's upstream NumPy ceiling remains documented.

    IT MOVED, AND THE TEST MOVED WITH IT. This read `setup.py` until
    2026-09-20, because that is where the reason was written -- in a
    comment. Item 400 took every comment out of `setup.py` and put the
    reasons in `docs/notes/setup.md`, so the string this looked for left
    with them and compat-matrix went red on a reason that had not been
    deleted at all.

    What this test is FOR is unchanged: the reason torchcam sits outside
    the core list and outside `all` must be findable by whoever next
    wonders why. `test_attribution_extra_is_not_in_all` above holds the
    behaviour; this holds the explanation. Where the explanation lives is
    item 400's business, not this test's.
    """
    notes = REPO_ROOT / "docs" / "notes" / "setup.md"
    assert notes.is_file(), (
        f"{notes} is gone. Item 400 moved setup.py's reasons there; if they "
        "have moved again, point this test at wherever they went rather "
        "than dropping the check."
    )
    written = notes.read_text(encoding="utf-8")
    assert "numpy<2.0.0" in written, (
        "nothing documents torchcam's spurious NumPy pin any more. If the "
        "upstream limitation is gone, widen the extra with resolver "
        "evidence; do not silently delete the reason it remains outside "
        "`all`."
    )
    assert "torchcam" in written, (
        "docs/notes/setup.md names the pin but not what it is about, so a "
        "reader who greps for torchcam will not find the reason."
    )


def test_tracker_extras_follow_their_upstream_python_ranges():
    """The aggregate extra resolves on 3.9 through 3.14.

    Trackastra requires Python 3.10 or newer. Ultrack 0.8 supports 3.13 but
    declares a strict Python 3.14 ceiling; older ultrack metadata admits 3.9
    while its required geff release does not. Both depend on torch, whose
    wheels end at Python 3.12 on Intel macOS. The same complete markers must
    appear in the named extra and the spelled-out ``all`` union.
    """
    from packaging.requirements import Requirement

    extras = _extras()
    expected = {
        "trackastra": (
            'python_version >= "3.10" and (sys_platform != "darwin" or '
            'platform_machine != "x86_64" or python_version < "3.13")'
        ),
        "ultrack": (
            'python_version >= "3.10" and python_version < "3.14" and '
            '(sys_platform != "darwin" or platform_machine != "x86_64" '
            'or python_version < "3.13") and (sys_platform != "linux" or '
            'platform_machine == "x86_64" or platform_machine == "AMD64")'
        ),
    }
    for name, marker in expected.items():
        for extra in (name, "all"):
            matches = [Requirement(spec) for spec in extras[extra]
                       if _name_of(spec) == name]
            assert len(matches) == 1, f"{extra}: expected one {name} pin"
            assert str(matches[0].marker) == marker


def test_intel_macos_313_does_not_request_nonexistent_torch_wheels():
    """Core metadata excludes only the unsupported Intel-macOS combination."""
    from packaging.requirements import Requirement

    for name in ("torch", "torchvision"):
        matches = [Requirement(spec) for spec in _core_dependencies()
                   if _name_of(spec) == name]
        assert len(matches) == 1
        marker = str(matches[0].marker)
        assert 'sys_platform != "darwin"' in marker
        assert 'platform_machine != "x86_64"' in marker
        assert 'python_version < "3.13"' in marker


def test_the_default_fractal_renderer_is_core_and_bundled():
    """A documented install and a PyInstaller app both contain VisPy."""
    core = {_name_of(spec) for spec in _core_dependencies()}
    assert "vispy" in core
    assert any(_name_of(spec) == "vispy" for spec in _extras()["fractal"])

    spec = (REPO_ROOT / "packaging" / "spacr.spec").read_text(
        encoding="utf-8")
    assert '"vispy"' in spec

    manifest = (REPO_ROOT / "MANIFEST.in").read_text(encoding="utf-8")
    assert "include packaging/spacr.spec" in manifest


def test_ci_installs_core_only_on_every_python_and_runs_the_fractal_extra():
    """Dependency declarations are exercised as installs, not only parsed.

    The six-version job must actually import from a core-only environment.
    Separately, the compatibility alias has to construct and paint the real
    VisPy widget under a software OpenGL display; an import-only check would
    miss VisPy's dynamically selected Qt backend.
    """
    workflow = (WORKFLOWS / "compat-matrix.yml").read_text(encoding="utf-8")

    assert 'python-version: ["3.11", "3.12", "3.13", "3.14"]' in workflow
    assert "matrix.python-version == '3.15'" not in workflow
    assert "Install the core graph and import spaCR" in workflow
    assert "--extra-index-url https://download.pytorch.org/whl/cpu ." in workflow
    install_step = workflow.split(
        "- name: Install the core graph and import spaCR", 1
    )[1].split("python - <<'PY'", 1)[0]
    assert "--only-binary :all:" in install_step
    assert "--no-binary trackpy,matplotlib-venn,gputil,websocket,asciitree" in install_step
    assert "import spacr" in workflow
    assert "leaked into the CPU default install" in workflow
    assert 'metadata.requires("spacr")' in workflow

    assert "fractal-runtime:" in workflow
    assert '".[fractal]"' in workflow
    assert "xvfb-run -a python" in workflow
    assert "libxcb-cursor0" in workflow
    assert "libxcb-icccm4" in workflow
    assert "libxcb-keysyms1" in workflow
    assert "Verify Qt xcb plugin dependencies resolve" in workflow
    header_name = "Install GLContext build headers (Linux ARM64)"
    headers = workflow.split("- name: " + header_name, 1)[1].split("- name:", 1)[0]
    assert "if: runner.os == 'Linux' && runner.arch == 'ARM64'" in headers
    assert "sudo apt-get install --no-install-recommends -y libx11-dev" in headers
    assert "||" not in headers
    assert workflow.index(header_name) < workflow.index("Install and smoke the exact wheel and sdist")
    assert '["ldd", str(plugin)]' in workflow
    assert 'assert "not found" not in result.stdout' in workflow
    assert 'assert DEFAULT_PATTERN == "orbit"' in workflow
    assert 'assert widget.backend_name == "gpu"' in workflow
    assert "app.processEvents()" in workflow


def test_ci_installs_and_runs_both_built_distribution_formats():
    """A build artifact must work away from the checkout, not merely exist."""
    workflow = (WORKFLOWS / "compat-matrix.yml").read_text(encoding="utf-8")

    assert "Install and run the built wheel and sdist" in workflow
    assert "for artifact in \"$wheel\" \"$sdist\"" in workflow
    assert 'pip install --no-deps "$artifact"' in workflow
    assert '"$environment/bin/python" -I' in workflow
    assert "spacr resolved outside the isolated install" in workflow
    assert 'importlib.metadata.version("spacr") == spacr.__version__' in workflow
    assert workflow.count("SPACR_DISABLE_PLUGINS=1") >= 3
    assert '"$environment/bin/spacr-run" --version' in workflow
    assert '"$environment/bin/spacr-run" --list' in workflow


def test_platform_matrix_consumes_both_exact_distribution_artifacts():
    """Every supported cell tests downloads, never the editable checkout."""
    workflow = (WORKFLOWS / "compat-matrix.yml").read_text(encoding="utf-8")
    metadata_job = workflow.split("\n  metadata:\n", 1)[1].split(
        "\n  current-python-installs:\n", 1
    )[0]
    install_job = workflow.split("\n  install:\n", 1)[1].split(
        "\n  wheel-availability:\n", 1
    )[0]

    assert "distribution_artifact: ${{ steps.distribution_name.outputs.name }}" in metadata_job
    assert "actions/upload-artifact@v7" in metadata_job
    assert "dist/*.whl" in metadata_job
    assert "dist/*.tar.gz" in metadata_job
    assert "${{ github.run_id }}-${{ github.run_attempt }}" in metadata_job

    assert "needs: metadata" in install_job
    assert "actions/download-artifact@v8" in install_job
    assert "name: ${{ needs.metadata.outputs.distribution_artifact }}" in install_job
    assert "Install and smoke the exact wheel and sdist" in install_job
    assert "packaging/smoke_distribution_artifacts.py" in install_job
    assert '--dist-dir "${{ runner.temp }}/spacr-dist"' in install_job
    assert '--extras "${{ matrix.extras }}"' in install_job
    assert "python -m pip install -e" not in install_job
    assert "pip install -e" not in install_job
    assert "PYTHONPATH:" not in install_job

    assert "Upload installed-artifact smoke evidence" in install_job
    assert "${{ strategy.job-index }}" in install_job
    assert "${{ github.run_id }}-${{ github.run_attempt }}" in install_job


def test_distribution_smoke_is_isolated_cross_platform_and_functional():
    """The handoff harness proves origin, CLI, core and Qt for both formats."""
    helper = REPO_ROOT / "packaging" / "smoke_distribution_artifacts.py"
    source = helper.read_text(encoding="utf-8")

    # The harness itself runs in the declared floor cell.
    ast.parse(source, filename=str(helper), feature_version=(3, 9))
    assert 'dist_dir.glob("*.whl")' in source
    assert 'dist_dir.glob("*.tar.gz")' in source
    assert '(("wheel", wheel), ("sdist", sdist))' in source
    assert 'name.endswith(".dist-info/METADATA")' in source
    assert "expected_version = _wheel_version(wheel)" in source
    assert 'distribution.read_text("direct_url.json")' in source
    assert 'f"checkout masked the installed artifact: {installed}"' in source
    assert 'environment.pop("PYTHONPATH", None)' in source
    assert '"-I",' in source

    assert '"--no-cache-dir"' in source
    assert '"--no-deps"' in source
    assert '"--force-reinstall"' in source
    assert 'sysconfig.get_path("scripts")' in source
    assert 'shutil.which("spacr-run", path=str(scripts))' in source
    assert '[entrypoint, "--version"]' in source
    assert '[entrypoint, "--list"]' in source
    assert 'AppScreen("measure")' in source
    assert '"spacr.timelapse"' in source

    # Durations are preserved for comparison, but only a generous hang guard
    # decides the job; hosted ARM and Windows runners are not microbenchmarks.
    assert "SMOKE_TIMEOUT_SECONDS = 180" in source
    assert '"install_seconds"' in source
    assert '"elapsed_seconds"' in source
    assert '"qt_seconds"' in source
    assert '"sha256": _sha256(artifact)' in source


def test_distribution_smoke_runs_the_installed_public_home_to_readiness():
    """A constructed screen is not proof that the installed app launches."""
    helper = REPO_ROOT / "packaging" / "smoke_distribution_artifacts.py"
    source = helper.read_text(encoding="utf-8")
    exercise = source.split("def _exercise_artifacts", 1)[1].split(
        "def _parser", 1
    )[0]
    workflow = (WORKFLOWS / "compat-matrix.yml").read_text(encoding="utf-8")

    # Home has its own fresh isolated child and is observed after the event
    # loop and a real paint, before the older core/AppScreen proxy runs.
    assert exercise.index('"--home-probe"') < exercise.index('"--probe"')
    assert 'item["home"] = _parse_json_line(home_process.stdout)' in exercise
    assert 'spacr_qt.run(["--no-setup"])' in source
    assert "timing.subscribe_readiness(observe)" in source
    assert 'entry.get("detail") != "__home__"' in source
    assert 'readiness.get("screen_tree_painted") is True' in source
    assert 'readiness.get("thread") == "MainThread"' in source
    assert '"painted_usable_controls"' in source
    assert '"SPACR_TIMING": "1"' in source
    assert '"SPACR_TIMING_IMPORTS": "0"' in source

    # The launch observation is made before shutdown can import cleanup code,
    # so an operation-only stack crossing the Home boundary fails the cell.
    assert "HEAVY_HOME_MODULES" in source
    for module in ("pandas", "scipy", "sklearn", "torch", "cellpose"):
        assert f'"{module}"' in source
    assert 'assert not heavy_at_ready' in source

    # Uploaded evidence is self-describing instead of relying on the job name
    # to recover which interpreter/platform produced its timing rows.
    assert "REPORT_SCHEMA_VERSION = 1" in source
    assert '"schema_version": REPORT_SCHEMA_VERSION' in source
    assert source.count('"environment": _runtime_environment()') >= 2
    assert "run the public Qt" in workflow
    assert "installed Home has painted a usable control" in workflow


@pytest.mark.parametrize("heavy_loaded", [False, True])
def test_installed_home_probe_requires_painted_lightweight_readiness(
        tmp_path, monkeypatch, capsys, heavy_loaded):
    """The child probe exits from readiness and rejects an eager stack."""
    import importlib.util
    import types

    helper_path = REPO_ROOT / "packaging" / "smoke_distribution_artifacts.py"
    spec = importlib.util.spec_from_file_location(
        "_spacr_distribution_smoke_test", helper_path
    )
    assert spec is not None and spec.loader is not None
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)

    callbacks = []
    timing = types.ModuleType("spacr.qt.timing")
    timing.subscribe_readiness = callbacks.append
    timing.unsubscribe_readiness = callbacks.remove

    class FakeApplication:
        quit_called = False

        @classmethod
        def instance(cls):
            return cls

        @classmethod
        def quit(cls):
            cls.quit_called = True

        @staticmethod
        def platformName():
            return "offscreen-test"

    qt = types.ModuleType("spacr.qt")

    def run(argv):
        assert argv == ["--no-setup"]
        assert len(callbacks) == 1
        callbacks[0]({
            "at": 1.25,
            "started_at": 0.25,
            "event_loop_started_at": 0.75,
            "duration_s": 1.0,
            "detail": "__home__",
            "name": "interactive Home",
            "screen_tree_painted": True,
            "painted_usable_controls": 2,
            "usable_controls": 3,
            "controls": ["StartButton", "SettingsButton"],
            "thread": "MainThread",
        })
        return 0

    qt.run = run
    qt.timing = timing
    spacr = types.ModuleType("spacr")
    spacr.__path__ = []
    spacr.__version__ = "1.5.test"
    spacr.qt = qt
    pyside = types.ModuleType("PySide6")
    pyside.__path__ = []
    pyside.__version__ = "6.test"
    widgets = types.ModuleType("PySide6.QtWidgets")
    widgets.QApplication = FakeApplication

    monkeypatch.setitem(sys.modules, "spacr", spacr)
    monkeypatch.setitem(sys.modules, "spacr.qt", qt)
    monkeypatch.setitem(sys.modules, "spacr.qt.timing", timing)
    monkeypatch.setitem(sys.modules, "PySide6", pyside)
    monkeypatch.setitem(sys.modules, "PySide6.QtWidgets", widgets)
    helper.HEAVY_HOME_MODULES = ("test_only_heavy_stack",)
    monkeypatch.setattr(
        helper,
        "_verified_install",
        lambda *_args: (spacr, tmp_path / "site-packages/spacr/__init__.py"),
    )
    if heavy_loaded:
        monkeypatch.setitem(
            sys.modules, "test_only_heavy_stack", types.ModuleType("heavy")
        )

    if heavy_loaded:
        with pytest.raises(
                AssertionError, match="operation-only import boundary"):
            helper._home_probe("1.5.test", "spacr-test.whl", tmp_path)
        return

    assert helper._home_probe(
        "1.5.test", "spacr-test.whl", tmp_path
    ) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["entry_point"] == "spacr.qt.run"
    assert result["home_readiness"]["painted_usable_controls"] == 2
    assert result["heavy_modules_at_ready"] == []
    assert result["environment"]["qt"] == "6.test"
    assert result["environment"]["qt_platform"] == "offscreen-test"
    assert FakeApplication.quit_called is True


def test_built_artifacts_are_audited_for_required_and_forbidden_files():
    """Runtime omissions and accidentally bundled review assets fail CI."""
    workflow = (WORKFLOWS / "compat-matrix.yml").read_text(encoding="utf-8")
    manifest = (REPO_ROOT / "MANIFEST.in").read_text(encoding="utf-8")

    assert "Audit built artifact inventories" in workflow
    assert '["git", "ls-files", "spacr"]' in workflow
    assert 'f"{label} omits runtime files: {missing}"' in workflow
    assert 'f"{label} ships excluded files: {forbidden}"' in workflow
    assert '"spacr/resources/icons/loading_spinner_logo (1).gif"' in workflow
    assert "exclude spacr/resources/icons/loading_spinner_logo*" in manifest
    assert "exclude spacr/resources/icons/loading_spinner_logo (1).gif" not in manifest


def test_packaged_icon_integrity_manifest_covers_every_flat_png():
    """The shipped icon inventory must describe the bytes users receive.

    The artifact inventory above proves both the PNGs and
    ``chosen_icons.json`` are present, but presence alone cannot catch a
    stale digest after artwork changes.  Keep this dependency-free so the
    packaging metadata job validates the complete installed icon set before
    uploading either distribution.
    """
    icon_root = REPO_ROOT / "spacr" / "resources" / "icons"
    recorded = json.loads(
        (icon_root / "chosen_icons.json").read_text(encoding="utf-8")
    )
    installed = {path.stem: path for path in icon_root.glob("*.png")}

    assert set(recorded) == set(installed), (
        "chosen_icons.json and the packaged flat PNG set disagree: "
        f"unrecorded={sorted(set(installed) - set(recorded))}, "
        f"stale={sorted(set(recorded) - set(installed))}"
    )
    digests = {
        name: hashlib.sha256(path.read_bytes()).hexdigest()
        for name, path in installed.items()
    }
    mismatched = {
        name: {
            "actual": digests[name],
            "recorded": row.get("sha256"),
        }
        for name, row in recorded.items()
        if digests[name] != row.get("sha256")
    }
    assert not mismatched, f"packaged icon digests are stale: {mismatched}"


@pytest.mark.parametrize(
    "banned, why",
    [
        ("segment-anything",
         "PyPI's segment-anything has one release (1.0, 2023-04-06) with empty "
         "author/homepage/summary; Meta never published SAM to PyPI. spacr "
         "imports it in zero files and cellpose depends on segment_anything "
         "itself."),
        ("aicspylibczi",
         "zero imports and zero raw-string references under spacr/; ships a "
         "manylinux x86_64 wheel only and its sdist needs CMake + libCZI "
         "headers, so it was the one dependency forcing a C++ source build on "
         "ARM Linux for a package spacr never imports."),
    ],
)
def test_removed_dependencies_stay_removed(banned, why):
    specs = list(_core_dependencies())
    for extra in _extras().values():
        specs.extend(extra)
    offenders = [s for s in specs if _name_of(s) == banned]
    assert not offenders, f"{banned} is back ({offenders}). It was removed because: {why}"


# ---------------------------------------------------------------------------
# 5. Dependencies and extras are well-formed and mutually consistent
# ---------------------------------------------------------------------------

def test_every_core_dependency_is_a_valid_requirement():
    from packaging.requirements import InvalidRequirement, Requirement
    for spec in _core_dependencies():
        try:
            Requirement(spec)
        except InvalidRequirement as exc:
            pytest.fail(f"invalid requirement {spec!r}: {exc}")


#: The platforms a marker is evaluated against when asking whether two
#: requirements for one package can both apply.
#:
#: Four, because that is the matrix spaCR ships to and the only thing a
#: marker here has ever had to distinguish. Python version is included
#: since several requirements key on it.
_PLATFORMS = (
    {"sys_platform": "linux", "platform_machine": "x86_64"},
    {"sys_platform": "darwin", "platform_machine": "x86_64"},
    {"sys_platform": "darwin", "platform_machine": "arm64"},
    {"sys_platform": "win32", "platform_machine": "AMD64"},
)
_PYTHONS = ("3.11", "3.12", "3.13", "3.14")


def _can_both_apply(first, second) -> bool:
    """Whether two requirements for one package are ever active together."""
    for platform in _PLATFORMS:
        for python in _PYTHONS:
            environment = dict(platform, python_version=python,
                               python_full_version=python + ".0")
            if all(r.marker is None or r.marker.evaluate(environment)
                   for r in (first, second)):
                return True
    return False


def test_no_duplicate_core_dependencies():
    """The deleted block declared pyqtgraph, pyqt6, pyqt6.sip, qtpy and
    superqt twice each. Duplication is how that went unnoticed.

    MARKER-AWARE, because two entries for one name are not always a
    duplicate. A package whose newest release has no wheel on one
    architecture is declared twice ON PURPOSE, with mutually exclusive
    markers -- llvmlite and numba are, for Intel macOS, where 0.46+
    publishes no wheel and pip would otherwise reach a source build that
    needs CMake.

    What makes that legitimate and a real duplicate not is whether the
    two can ever be active AT ONCE. A pair that can is a conflict the
    resolver reports as unsatisfiable; a pair that cannot is one
    requirement written per platform. So the question asked here is that
    one, over the four platforms spaCR ships to.
    """
    from packaging.requirements import Requirement

    by_name: dict[str, list] = {}
    for spec in _core_dependencies():
        by_name.setdefault(_name_of(spec), []).append(Requirement(spec))

    dupes = []
    for name, requirements in by_name.items():
        for index, first in enumerate(requirements):
            for second in requirements[index + 1:]:
                if _can_both_apply(first, second):
                    dupes.append((str(first), str(second)))
    assert not dupes, (
        f"core dependencies declared twice for one platform: {dupes}. "
        f"Two that can both apply is a conflict; split them with mutually "
        f"exclusive markers or declare one.")


def test_a_package_split_by_marker_covers_every_platform():
    """The other half: mutually exclusive markers must not leave a gap.

    Two requirements that can never BOTH apply are correct; two that can
    never EITHER apply on some platform are an undeclared dependency,
    which shows up as an ImportError at runtime rather than at install.
    """
    from packaging.requirements import Requirement

    by_name: dict[str, list] = {}
    for spec in _core_dependencies():
        by_name.setdefault(_name_of(spec), []).append(Requirement(spec))

    gaps = []
    for name, requirements in by_name.items():
        if len(requirements) < 2:
            continue
        for platform in _PLATFORMS:
            environment = dict(platform, python_version="3.12",
                               python_full_version="3.12.0")
            if not any(r.marker is None or r.marker.evaluate(environment)
                       for r in requirements):
                gaps.append((name, platform))
    assert not gaps, (
        f"packages declared per platform with a platform left out: {gaps}")


def test_native_features_are_optional_on_python_314():
    """CZI stays excluded without wheels; the qualified btrack backend is core."""
    from packaging.markers import default_environment
    from packaging.requirements import Requirement

    environment = default_environment()
    environment.update(python_version="3.14", python_full_version="3.14.7",
                       sys_platform="linux", platform_system="Linux",
                       platform_machine="x86_64")
    core = [Requirement(spec) for spec in _core_dependencies()]
    active = {r.name.lower() for r in core
              if r.marker is None or r.marker.evaluate(environment)}
    assert "pylibczirw" not in active
    assert "btrack" in active
    assert "mahotas" in active
    extras = _extras()
    assert "pylibczirw" in {_name_of(spec) for spec in extras["czi"]}
    assert "btrack" in {_name_of(spec) for spec in extras["btrack"]}


def test_every_extra_is_non_empty_and_well_formed():
    from packaging.requirements import InvalidRequirement, Requirement
    extras = _extras()
    assert extras, "no extras declared"
    for name, specs in extras.items():
        assert re.fullmatch(r"[A-Za-z0-9]([A-Za-z0-9._-]*[A-Za-z0-9])?", name), \
            f"extra name {name!r} is not a valid PEP 685 extra"
        assert specs, f"extra {name!r} is empty; an empty extra is a lie in the metadata"
        for spec in specs:
            try:
                Requirement(spec)
            except InvalidRequirement as exc:
                pytest.fail(f"extra {name!r}: invalid requirement {spec!r}: {exc}")


def test_extras_do_not_contradict_the_core_pins():
    """Feature aliases may have broader markers; simultaneously active ranges must intersect."""
    from packaging.markers import default_environment
    from packaging.requirements import Requirement
    from packaging.specifiers import SpecifierSet
    from packaging.version import Version

    core = {}
    for raw in _core_dependencies():
        core.setdefault(_name_of(raw), []).append(Requirement(raw))
    for extra, specs in _extras().items():
        for raw in specs:
            alias = Requirement(raw)
            for required in core.get(_name_of(raw), ()):
                for version in ("3.9", "3.10", "3.11", "3.12", "3.13", "3.14"):
                    for system, platform, machine in (("Linux", "linux", "x86_64"),
                            ("Windows", "win32", "AMD64"),
                            ("Darwin", "darwin", "arm64"),
                            ("Darwin", "darwin", "x86_64")):
                        environment = default_environment()
                        environment.update(python_version=version,
                            python_full_version=version+".0", platform_system=system,
                            sys_platform=platform, platform_machine=machine)
                        if any(r.marker and not r.marker.evaluate(environment)
                               for r in (alias, required)):
                            continue
                        combined = SpecifierSet(str(alias.specifier)+","+str(required.specifier))
                        candidates = {Version("0"), Version("1")}
                        for spec in combined:
                            if "*" in spec.version:
                                continue
                            value = Version(spec.version)
                            candidates.add(value)
                            candidates.add(Version(f"{value.major}.{value.minor}.{value.micro+1}"))
                        assert any(v in combined for v in candidates), (
                            extra, raw, str(required), environment)


def test_all_extra_is_exactly_the_union_of_what_it_aggregates():
    """``spacr[all]`` is spelled out rather than recursive, so it can drift.
    This is the thing that stops it.

    ``boosting`` joined the aggregation on 2026-07-27, when catboost and
    lightgbm were declared for the first time (both are imported inside the
    ``elif`` that selects them, in spacr/ml.py and spacr/hyperparam.py, and
    neither was declared anywhere).

    ``anndata`` joined it when ``spacr/anndata_export/`` landed. It is a
    pure-Python wheel on every platform spaCR supports and its heaviest
    dependency, h5py, publishes wheels for all of them, so unlike
    ``attribution`` it constrains nothing — the extra exists to keep h5py out
    of a plain ``pip install spacr``, not because ``all`` cannot have it.

    ``tem`` joined it with N690: ``mrcfile`` (BSD, pure Python, numpy only)
    reads MRC electron micrographs in Make Masks.

    ``clustering`` joined it with item 855 (maintainer decision 2026-11-08):
    phate, leidenalg and igraph, the PHATE + Leiden steps of the OPS cluster
    benchmark.

    ``cluster_search`` joined it with item 1123: infomap, pacmap, trimap and
    pymde, the optional methods and maps of the OPS cluster search;
    ``cluster`` is its short name and must list the same packages
    (``test_cluster_extra_is_the_cluster_search_extra``).

    ``yaml`` joined it with item 1187d: pyyaml reads YAML settings files
    through ``spacr <command> --settings run.yaml``. It runs as pure Python
    (its libyaml speed-up is optional) and has wheels on every platform, so
    it constrains nothing.

    ``attribution`` is deliberately NOT aggregated, and that is the
    interesting entry. torchcam declares ``numpy<2.0.0``; no numpy satisfying
    that has a cp313 wheel; so putting it in ``all`` would make
    ``pip install spacr[all]`` a hard ResolutionImpossible on Python 3.13 —
    reintroducing, through the extra most likely to be typed by someone who
    just wants everything, exactly the failure that moving torchcam out of the
    core dependencies removed. See ``test_attribution_extra_is_not_in_all``.
    """
    extras = _extras()
    assert "all" in extras, "the `all` extra disappeared"
    aggregated = ("qt", "fractal", "tutorial", "trackastra", "ultrack",
                  "boosting", "plaque", "czi", "nd2", "lif", "zernike",
                  "btrack", "anndata", "tem", "clustering", "cluster_search", "cluster",
                  "yaml")
    expected = set()
    for name in aggregated:
        assert name in extras, f"`all` claims to aggregate {name!r}, which is gone"
        expected.update(extras[name])
    assert set(extras["all"]) == expected, (
        "spacr[all] drifted from the union of "
        f"{aggregated}.\n  only in all: {sorted(set(extras['all']) - expected)}"
        f"\n  missing from all: {sorted(expected - set(extras['all']))}"
    )


def test_cluster_extra_is_the_cluster_search_extra():
    """spacr[cluster] and spacr[cluster_search] install the same optional methods and maps (item 1123)."""
    extras = _extras()
    assert sorted(extras["cluster"]) == sorted(extras["cluster_search"])
    names = {re.split(r"[<>=!;\[ ]", r, maxsplit=1)[0].lower() for r in extras["cluster"]}
    assert {"pymde", "pacmap", "trimap", "infomap"} <= names
    assert not names & {"torch", "graph-tool"}


def test_format_reader_extras_exist():
    """The Wave-3 boundary, declared in advance.

    ``mahotas`` is the load-bearing one: 1.4.18 publishes cp310-cp312 with
    manylinux **x86_64 only**, has never published a cp313 or cp314 wheel at
    any version, and last published aarch64 in 1.4.13. It is what caps the
    Python ceiling next to numpy, and what forces a C++ toolchain on ARM
    Linux. ``pylibCZIrw`` blocks only 3.14 (5.1.1 already ships cp313 plus
    aarch64 and macOS arm64); czifile, readlif and nd2reader are pure Python
    and block nothing.

    pylibCZIrw is now optional and loaded only by the high-performance CZI
    conversion path, which keeps core installation viable on Python 3.14.
    The remaining reader extras preserve explicit feature installs.
    """
    extras = _extras()
    for name in ("czi", "nd2", "lif", "zernike"):
        assert name in extras, f"format extra {name!r} is missing"


# ---------------------------------------------------------------------------
# 6. The pyproject.toml / setup.py split keeps working
# ---------------------------------------------------------------------------

def test_dynamic_covers_every_field_setup_py_supplies():
    """If a field is supplied by setup.py but not listed in ``dynamic``,
    setuptools drops it from the built metadata — silently. Losing
    ``entry-points`` this way would ship a package with no ``spacr`` command
    and a green build."""
    dynamic = set(_dynamic_fields())
    required = {
        "version", "description", "readme",
        "dependencies", "optional-dependencies",
        "entry-points", "scripts",
    }
    missing = required - dynamic
    assert not missing, (
        f"pyproject.toml [project].dynamic is missing {sorted(missing)}, but "
        f"setup.py still supplies them"
    )


def test_pyproject_does_not_statically_declare_dynamic_fields():
    """A field cannot be both static and dynamic; setuptools errors out."""
    data = _toml_loads(_pyproject_text())
    if data is None:
        pytest.skip(
            "no TOML parser available (install tomli on Python 3.9/3.10)")
    project = data["project"]
    for field in _dynamic_fields():
        assert field not in project, (
            f"{field!r} is listed in `dynamic` and also declared statically"
        )


def test_build_backend_declares_a_setuptools_floor():
    """setuptools < 61 ignores ``[project]`` entirely — it would drop
    requires-python from the built metadata rather than fail loudly."""
    data = _toml_loads(_pyproject_text())
    if data is None:
        text = _pyproject_text()
        assert re.search(r'setuptools\s*>=\s*\d+', text), \
            "build-system.requires does not pin a setuptools floor"
        return
    reqs = data["build-system"]["requires"]
    from packaging.requirements import Requirement
    floors = [
        s for r in reqs
        for s in Requirement(r).specifier
        if Requirement(r).name == "setuptools" and s.operator in (">=", "==", ">")
    ]
    assert floors, f"build-system.requires={reqs} pins no setuptools floor"


def test_setup_py_still_exposes_what_the_packaging_scripts_parse():
    """Guards the *next* refactor, not this one.

    packaging/build_macos.sh, packaging/build_windows.ps1 and
    packaging/build_debian.sh all regex ``VERSION = "..."`` straight out of
    setup.py, and build_debian.sh then runs ``python3 setup.py`` under stdeb.
    Four tests ast-parse or regex other parts of it. Finishing the move to
    pyproject.toml means updating those first — not discovering it from a
    broken installer build.
    """
    src = SETUP_PY.read_text(encoding="utf-8")
    assert re.search(r"^VERSION\s*=\s*['\"][^'\"]+['\"]", src, re.MULTILINE), \
        "packaging/build_{macos,windows,debian} regex this line out of setup.py"
    assert _literal_kwarg("entry_points"), \
        "tests/test_gui_dispatch_call_styles.py ast-parses entry_points here"
    assert _literal_kwarg("extras_require"), \
        "tests/test_timelapse_ultrack.py regexes extras_require['ultrack'] here"
    assert _literal_kwarg("install_requires") is not None


def test_no_console_script_name_is_declared_twice():
    """setuptools REFUSES a duplicate entry point, so a repeat is not a tidy-up.

    `spacr-make-masks` was declared twice on 2026-09-14 -- same name, same
    target, about twenty lines apart, and EACH DECLARATION CARRIED ITS OWN
    COMMENT explaining why the command exists. That is how it survived two
    readings: from where either copy sits it reads as the only one, and
    neither looks like a duplicate.

    The cost was out of all proportion to the mistake. The build fails before
    it starts --

        error in spacr setup command: Duplicate element EntryPoint(
          name='spacr-make-masks', ...) encountered.
        ERROR Backend subprocess exited when trying to invoke
          get_requires_for_build_sdist

    -- so every packaging and wheel-install cell of the compatibility matrix
    went red on a build that never ran, and the entry point itself was never
    the thing under test. Nothing in the suite could see it: the tests that
    read this dict all ask whether a particular script is PRESENT, and a
    duplicate is present twice.

    One Counter is the whole guard.
    """
    from collections import Counter

    entry_points = _literal_kwarg("entry_points") or {}
    duplicates = {}
    for group, declarations in entry_points.items():
        names = Counter(
            str(declaration).split("=", 1)[0].strip()
            for declaration in declarations
        )
        repeated = {name: count for name, count in names.items() if count > 1}
        if repeated:
            duplicates[group] = repeated
    assert duplicates == {}, (
        f"a duplicate entry point stops the build before it starts: {duplicates}"
    )



@pytest.mark.parametrize("group", ["core", "qt", "flowview", "tutorial", "all"])
def test_qt_requirements_keep_the_binding_exclusion_on_older_python(group):
    """Retain the Qt binding exclusion on interpreters before Python 3.15.

    Exactly one PySide6 requirement applies on each platform. macOS also
    stops below 6.11: Qt 6.11.0-6.12.0 segfault in the Cocoa accessibility
    bridge when a table whose cells an assistive client has read is sorted
    (QAccessibleCache::deleteInterface), which 6.10.3 and earlier do not.
    """
    from packaging.requirements import Requirement

    values = _core_dependencies() if group == "core" else _extras()[group]
    requirements = [Requirement(value) for value in values
                    if _name_of(value) == "pyside6"]
    for platform, allowed, refused in (
            ("linux", ("6.6.3.1", "6.11.2", "6.12.1"), ("6.5.3", "6.12.0", "7.0")),
            ("win32", ("6.6.3.1", "6.11.2", "6.12.1"), ("6.5.3", "6.12.0", "7.0")),
            ("darwin", ("6.6.3.1", "6.10.3"), ("6.5.3", "6.11.0", "6.11.2", "6.12.0", "6.12.1", "7.0"))):
        applying = [r for r in requirements
                    if r.marker is None or r.marker.evaluate({"sys_platform": platform, "python_version": "3.14", "extra": group})]
        assert len(applying) == 1, (group, platform, applying)
        specifier = applying[0].specifier
        for version in allowed:
            assert version in specifier, (group, platform, version)
        for version in refused:
            assert version not in specifier, (group, platform, version)


def test_native_contrast_install_excludes_the_same_broken_qt_release():
    """The no-dependency native GUI install must honor the binding exclusion."""
    import shlex
    from packaging.requirements import Requirement

    workflow = (WORKFLOWS / "startup-contrast-native.yml").read_text(encoding="utf-8")
    requirements = [Requirement(token)
                    for line in workflow.splitlines() if "pip install" in line
                    for token in shlex.split(line.strip())
                    if token.startswith("PySide6")]
    assert len(requirements) == 1
    specifier = requirements[0].specifier
    assert "6.12.0" not in specifier
    for version in ("6.8.0", "6.11.2", "6.12.1"):
        assert version in specifier
    assert "6.6.3.1" not in specifier
    assert "7.0" not in specifier


def test_console_scripts_and_extras_agree_about_qt():
    """The Qt entry points must have a declared PySide6 dependency.

    Current packages declare it in core. The fallback check also recognizes
    older metadata that provided the dependency through the Qt extra.
    """
    entry_points = _literal_kwarg("entry_points") or {}
    scripts = entry_points.get("console_scripts", [])
    qt_scripts = [s for s in scripts if "spacr.qt" in s]
    assert qt_scripts, "no Qt console script found; did the entry points move?"

    core = {_name_of(s) for s in _core_dependencies()}
    extras = _extras()
    if "pyside6" not in core:
        assert "pyside6" in {_name_of(s) for s in extras.get("qt", [])}, (
            "PySide6 is in neither the core dependencies nor the `qt` extra, "
            f"yet these console scripts launch the Qt GUI: {qt_scripts}"
        )


# --- the measured layout policy ships in both distributions (359) ----------

def test_the_layout_policy_is_declared_for_the_wheel_and_the_sdist():
    """Both, or the artifact reaches half the users who install spaCR.

    Instruction 359 asks that the generated policy "be installed in both
    wheel and sdist". Those are two different declarations -- `package_data`
    in setup.py fills the wheel, `MANIFEST.in` fills the sdist -- and
    listing one is the failure mode, because a wheel install would work and
    a source install would silently fall back to the default window size
    with nothing to say why.
    """
    root = Path(__file__).resolve().parent.parent
    setup_py = (root / "setup.py").read_text(encoding="utf-8")
    manifest = (root / "MANIFEST.in").read_text(encoding="utf-8")

    assert "resources/layout_policy.json" in setup_py, (
        "the wheel would not carry the measured layout policy")
    assert "spacr/resources/layout_policy.json" in manifest, (
        "the sdist would not carry the measured layout policy")


def test_the_layout_policy_reader_imports_nothing_heavy():
    """359: loaded "without importing heavy scientific or GPU libraries".

    Asserted on the SOURCE rather than on `sys.modules`, because by the
    time a test runs, half the package is imported already and an
    accidental `import numpy` at the top of the reader would be invisible.
    """
    root = Path(__file__).resolve().parent.parent
    source = (root / "spacr" / "qt" / "_layout_policy.py").read_text(
        encoding="utf-8")
    for heavy in ("import numpy", "import pandas", "import torch",
                  "import matplotlib", "from PySide6", "import PySide6",
                  "import cellpose"):
        assert heavy not in source, (
            f"the layout-policy reader imports {heavy!r}; the Qt metrics "
            "are supposed to arrive as arguments so this can be read "
            "without a display")


def _release_exists(version: str) -> bool:
    """Has ``version`` actually been released, i.e. is ``v<version>`` tagged?

    THE ANSWER DECIDES WHETHER A POST-RELEASE CHECK CAN BE SATISFIED AT ALL.
    `release.yml` tags only after it has published, so an untagged version is
    one whose Zenodo DOI has not been minted and whose PyPI sdist does not
    exist. Asserting against either of those before the release is asserting
    against something the release itself creates.

    Offline and git-only on purpose: the release build has no network, and a
    check that needs one would be skipped exactly where it matters.
    """
    import subprocess

    try:
        done = subprocess.run(
            ["git", "tag", "--list", f"v{version}"],
            cwd=REPO_ROOT, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):      # no git, no tags
        return False
    return bool(done.stdout.strip())


def test_the_citation_version_doi_is_the_one_for_the_version_it_claims():
    """A bump moves `version:` and leaves `doi:` behind. Catch that here.

    `packaging/release.py` rewrites exactly two fields in CITATION.cff --
    `version` and `date-released` -- so a release bumps the version and
    silently keeps the PREVIOUS release's Zenodo DOI. `packaging/README.md`
    names that exact failure ("never substitute an older release's version
    DOI") and, until this test, nothing enforced it.

    Since 2026-09-26 `release.yml`'s `release-metadata` job writes the new
    DOI once Zenodo mints it (`release.py sync-release-metadata`). This test
    is what notices when that job did not run or did not finish.

    The check is offline and needs no Zenodo call: the version DOI's own
    description states which release it belongs to, so the file is asked
    whether it agrees with itself.

    THE CONCEPT DOI IS NOT THE VERSION DOI and the two must not be swapped.
    The concept DOI resolves to whatever is newest, which is the right thing
    for a README badge and the wrong thing for a citation that is supposed to
    name the code a result came from.
    """
    import re

    # SKIPPED, NOT FAILED, WHERE PyYAML IS ABSENT. compat-matrix's "Packaging
    # metadata" job installs build tooling ONLY and says why: it exists to
    # prove the distribution builds without the full dependency graph. This
    # test introduced the first `import yaml` in the file, which turned that
    # job red -- so the fix belongs here rather than in the job's dependency
    # list, where it would erode the thing the job is there to prove. The
    # guard still runs everywhere the real suite does.
    yaml = pytest.importorskip(
        "yaml", reason="PyYAML absent: the packaging-tooling-only job "
                       "deliberately omits it")

    citation = yaml.safe_load(
        (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    version = str(citation["version"])
    identifiers = citation.get("identifiers") or []

    version_dois = [
        entry for entry in identifiers
        if entry.get("type") == "doi"
        and re.search(r"\bspaCR\s+\d[\d.]*", str(entry.get("description", "")))
    ]
    assert len(version_dois) == 1, (
        "CITATION.cff should carry exactly one version DOI, whose description "
        f"names the release it belongs to; found {len(version_dois)}")

    entry = version_dois[0]
    named = re.search(r"\bspaCR\s+(\d[\d.]*)",
                      str(entry["description"])).group(1).rstrip(".")
    if not _release_exists(version):
        # THIS CHECK CANNOT GATE THE RELEASE THAT CREATES WHAT IT CHECKS.
        # Zenodo mints a version DOI only after the GitHub release exists, so
        # between the bump and the publish there is no DOI to name. Asserting
        # here made `release.yml`'s build step fail, which SKIPPED the publish
        # -- a deadlock, not a window: the DOI could never be minted because
        # the check that wanted it prevented the release.
        #
        # What the check is FOR is unchanged and still runs the moment the tag
        # exists: a released version whose CITATION.cff still carries the
        # previous release's DOI is the defect `packaging/README.md` names.
        pytest.skip(
            f"spaCR {version} is not tagged yet, so its Zenodo DOI cannot "
            f"exist; this check resumes once v{version} is released. "
            f"CITATION.cff currently names spaCR {named}.")
    assert not str(entry["description"]).startswith("Version DOI: pending for "), (
        f"spaCR {version} is released but CITATION.cff still carries the "
        f"pending marker from `packaging/release.py bump`; run "
        f"`packaging/release.py sync-release-metadata` to record its DOI.")
    assert named == version, (
        f"CITATION.cff says version {version!r} but its version DOI "
        f"{entry['value']!r} is described as belonging to spaCR {named!r}. A "
        f"release bumped the version without minting the new Zenodo DOI into "
        f"this file -- see packaging/README.md.")

    assert str(citation.get("doi")) == str(entry["value"]), (
        "the top-level `doi:` is what GitHub's citation widget shows, so it "
        "must be the version DOI, not the concept DOI")

    concept = [one for one in identifiers
               if one.get("type") == "doi" and one is not entry]
    assert concept, (
        "CITATION.cff should also carry the concept DOI, which resolves to "
        "the latest release and is what README.rst cites")
    assert str(concept[0]["value"]) != str(entry["value"]), (
        "the concept DOI and the version DOI are different identifiers; "
        "listing the same value twice defeats the point of having both")


def test_the_conda_recipe_names_the_version_this_repo_ships():
    """59: keep the in-repo recipe honest about which release it names.

    The recipe carries a version AND the sha256 of that version's sdist, and
    nothing updates either when `packaging/release.py bump` runs -- the same
    shape as the CITATION.cff DOI trap next door, so it drifts silently.

    WHAT THIS DOES NOT GUARD, corrected 2026-09-14. This docstring used to say
    "conda-forge would cheerfully publish 1.5.0.4 as the current package while
    PyPI served 1.5.0.6". THAT IS FALSE and it was false when written.
    conda-forge does not build from this file. It builds from
    `conda-forge/spacr-feedstock`, which has existed since 2026-08-27 and
    which the autotick bot updates on its own -- it merged v1.5.0.6 on
    2026-09-10 and v1.5.0.7 on 2026-09-13, both `[bot-automerge]`, neither
    touching this repository.

    SO THIS FILE IS A MIRROR, not a gate, and this test keeps the mirror from
    lying to whoever reads it. That is a smaller job than the one the old
    docstring claimed, and worth saying plainly: a test whose stated reason is
    wrong gets deleted by the next person who checks the reason.

    Checked offline. The sha256 cannot be verified without the network, so
    this asserts only what it can: that the version matches, and that the
    URL the recipe fetches names that same version. A stale sha beside a
    fresh version fails the conda-forge build loudly, which is the safe
    direction.
    """
    import re

    recipe_path = REPO_ROOT / "conda-forge" / "recipe" / "recipe.yaml"
    if not recipe_path.exists():                       # recipe is optional
        pytest.skip("no conda-forge recipe in this checkout")

    recipe = recipe_path.read_text(encoding="utf-8")
    declared = re.search(r'version:\s*"([^"]+)"', recipe)
    assert declared, "the recipe declares no version"

    setup = (REPO_ROOT / "setup.py").read_text(encoding="utf-8")
    shipped = re.search(r'VERSION\s*=\s*"([^"]+)"', setup).group(1)
    if not _release_exists(shipped):
        # Same deadlock as the DOI check above. The recipe carries the sha256
        # of a PyPI sdist, so it can only name a version that has been
        # published -- and it cannot be updated before the release that
        # publishes it. It follows the release; it cannot precede it.
        pytest.skip(
            f"spaCR {shipped} is not tagged yet, so no sdist exists for the "
            f"recipe to name; this check resumes once v{shipped} is "
            f"released. The recipe currently builds {declared.group(1)}.")
    assert declared.group(1) == shipped, (
        f"the conda-forge recipe builds {declared.group(1)!r} but this repo "
        f"ships {shipped!r}. Bump the recipe and replace its sha256 with the "
        f"new sdist's so this reference mirror describes the current release. "
        "The independently maintained feedstock controls conda publication.")

    # To end-of-line, not \S+: the URL contains "${{ version }}", whose
    # spaces would truncate the match and make this assertion fail on a
    # recipe that is doing exactly the right thing.
    url = re.search(r"url:[ \t]*(.+)", recipe)
    assert url and "${{ version }}" in url.group(1), (
        "the recipe's source URL should interpolate ${{ version }} so the "
        "version and the file fetched cannot disagree")


@pytest.mark.skipif("SPACR_PYPI_DIST_DIR" not in os.environ,
                    reason="runs on the built files of a release, before they are uploaded")
def test_the_built_wheel_passes_the_check_that_follows_the_upload():
    """``verify-pypi-source`` runs here on the files to upload, with the answer PyPI will give for them.

    For 1.6.0.2 it ran only after the upload and failed there.
    """
    import importlib.util
    import zipfile
    from email import message_from_string

    spec = importlib.util.spec_from_file_location("release_before_upload", REPO_ROOT / "packaging/release.py")
    release = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(release)
    directory, commit = Path(os.environ["SPACR_PYPI_DIST_DIR"]), os.environ["SPACR_PYPI_README_REF"]
    (wheel,) = directory.glob("*.whl")
    with zipfile.ZipFile(wheel) as archive:
        (name,) = [n for n in archive.namelist() if n.endswith(".dist-info/METADATA")]
        metadata = message_from_string(archive.read(name).decode("utf-8"))
    published = {"info": {"name": metadata["Name"], "version": metadata["Version"],
                          "description": metadata.get_payload()}}
    assert release.verify_pypi_source(directory, published, metadata["Version"], commit) == commit
