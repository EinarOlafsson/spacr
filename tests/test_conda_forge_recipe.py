"""Contracts for the one-time conda-forge recipe and update-bot setup."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest
import yaml
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet

ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / "conda-forge" / "recipe" / "recipe.yaml"
BOT_CONFIG = ROOT / "conda-forge" / "conda-forge.yml"
SETUP = ROOT / "setup.py"

CONDA_NAMES = {
    "torch": "pytorch",
    "opencv-python-headless": "opencv",
    "matplotlib": "matplotlib-base",
    "matplotlib-venn": "matplotlib-venn",
    "tables": "pytables",
    "huggingface-hub": "huggingface_hub",
}

# The conda package is an application distribution, not only setup.py's core
# library wheel. This is the one deliberate conda-only runtime addition:
# Cellpose's recipe currently omits its SAM import.
#
# pyside6 and qtawesome used to be here for the reason the name says -- spaCR's
# Qt extra cannot be selected through conda package extras. They are core
# dependencies of the wheel as of 2026-08-17 ("lets stop hiding the qt behind
# a qt"), so they arrive through `expected` now and naming them here as well
# would only hide it if they were ever removed from setup.py.
CONDA_APPLICATION_DEPENDENCIES = {
    "segment-anything",
}


#: Split by complementary markers in setup.py and left out of the recipe on
#: purpose. EMPTY SINCE 2027-01-01: numba and llvmlite were here, excused by
#: a recipe comment saying a noarch package cannot carry a marker. True, and
#: not a reason to omit them -- conda-forge builds llvmlite for macOS x86_64,
#: which is the platform the pip marker exists for, so the recipe can name
#: the unconditional range exactly as it does for numpy. The feedstock names
#: both as of the hand-written 1.6.0.7 fix. Anything genuinely unavailable on
#: a platform belongs in the tool's ALLOWED_ABSENT, with its reason.
OMITTED_MARKED_SPLITS: set[str] = set()


def _recipe_text() -> str:
    """The recipe with its ``${{ context }}`` values resolved."""
    return _tool().resolve_context(RECIPE.read_text(encoding="utf-8"))


def _tool():
    """``tools/check_conda_forge_recipe.py``, which owns this parsing.

    The tool and this test ask the same question of the same two files, so
    they share one implementation of reading them rather than two that can
    disagree.
    """
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "check_conda_forge_recipe", ROOT / "tools/check_conda_forge_recipe.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _recipe_pythons() -> list:
    """The Pythons THE RECIPE admits, not a list written down here.

    THIS USED TO BE A LITERAL ENDING IN 3.9 and that is how 33 dependencies
    went missing from the published conda 1.6.0.7. setup.py gates its
    duckdb / pyarrow / zarr / anndata block with ``python_version >= "3.10"``;
    evaluated against a 3.9 environment every one of those markers is false,
    so none of them counted as core and the recipe was held to a list that
    never mentioned them. The comment here argued that dropping 3.9 would
    "demand ~35 new recipe entries" -- it would have, and they were the
    entries a conda user needed to open a project at all.
    """
    run = _tool().recipe_run_requirements(_recipe_text())
    pythons = _tool().pythons_the_recipe_supports(run.get("python", ""))
    assert pythons, "the recipe admits no Python at all"
    return pythons


def _environments() -> list:
    """Every platform and Python the recipe claims."""
    return [
        {"sys_platform": platform, "platform_system": system, "platform_machine": machine,
         "python_version": python, "python_full_version": python + ".0",
         "os_name": "nt" if platform == "win32" else "posix",
         "platform_release": "10" if platform == "win32" else "24.0.0",
         "implementation_name": "cpython", "platform_python_implementation": "CPython"}
        for platform, system, machines in (("linux", "Linux", ("x86_64", "aarch64")),
                                           ("darwin", "Darwin", ("x86_64", "arm64")),
                                           ("win32", "Windows", ("AMD64", "ARM64")))
        for machine in machines
        for python in _recipe_pythons()
    ]


def _normalise(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def test_conda_recipe_covers_every_core_dependency():
    """Every package setup.py requires is in the run list, in the same range.

    THE RULE CHANGED ON 2027-01-01, and the old one is why conda 1.6.0.7
    shipped without duckdb. It was: a requirement carrying an environment
    marker is expected in the recipe only when its halves cover EVERY
    platform and Python, since a `noarch` package cannot express a marker.
    The first half of that is sound -- `win10toast` is Windows-only and
    listing it would make a Windows library a hard dependency on Linux. The
    second half is where it went wrong, because "every platform and Python"
    was evaluated against a written-down list that still contained 3.9, so
    setup.py's whole ``python_version >= "3.10"`` block fell out.

    THE RULE NOW is the tool's: a package an environment marker admits
    ANYWHERE in the recipe's own platform and Python window has to be in the
    run list, and a package conda-forge genuinely cannot provide everywhere
    is named in the tool's ALLOWED_ABSENT with its reason. That keeps one
    implementation of the question rather than two that can disagree -- this
    test and `tools/check_conda_forge_recipe.py` now differ only in what
    they do with the answer.
    """
    tool = _tool()
    gap = tool.dependency_gap(
        tool._dependency_literal(SETUP.read_text(encoding="utf-8")),
        _recipe_text())
    assert not gap["missing"], (
        "conda users would not get these packages at all, and `--no-deps` "
        f"means the build cannot notice: {gap['missing']}")
    assert not gap["differs"], (
        f"the same package is required in a different range: {gap['differs']}")
    assert set(gap["extra"]) == CONDA_APPLICATION_DEPENDENCIES, (
        "the recipe requires packages setup.py does not, and they are not "
        f"the deliberate conda-only additions: {sorted(gap['extra'])}")


def test_the_recipe_window_is_the_one_the_recipe_declares():
    """The 3.9 that hid 33 dependencies cannot come back unnoticed."""
    assert _recipe_pythons()[0] >= "3.10", (
        "the dependency rule is evaluated below Python 3.10, where every "
        "`python_version >= \"3.10\"` marker in setup.py is false and the "
        "whole duckdb/pyarrow/zarr block stops counting as required")


def test_conda_recipe_is_noarch_and_uses_a_verified_pypi_archive():
    # The RAW text: this is the one test that asks whether the recipe writes
    # `${{ version }}` rather than what it resolves to.
    text = RECIPE.read_text(encoding="utf-8")
    recipe = yaml.safe_load(text)
    assert recipe["build"]["noarch"] == "python"
    assert "--no-deps" in recipe["build"]["script"]
    assert (
        "pypi.org/packages/source/s/spacr/spacr-${{ version }}.tar.gz"
        in recipe["source"]["url"]
    )
    assert re.fullmatch(r"[0-9a-f]{64}", recipe["source"]["sha256"])
    assert recipe["extra"]["recipe-maintainers"] == ["EinarOlafsson"]


def test_conda_recipe_exercises_heavy_and_desktop_imports_without_pip_metadata():
    """The SAM conda package imports but has no dist-info for ``pip check``."""
    recipe = yaml.safe_load(_recipe_text())
    python_imports = {
        name
        for test in recipe["tests"]
        for name in test.get("python", {}).get("imports", [])
    }
    scripts = [
        command
        for test in recipe["tests"]
        for command in test.get("script", [])
    ]
    # Either form counts. The feedstock asks for the heavy imports in a
    # script command -- `import cellpose, segment_anything, torch; from spacr
    # import measure` -- rather than in the `imports` list, which runs them
    # the same way and additionally proves they import TOGETHER. What must
    # not happen is that none of them is exercised at all.
    wanted = {"spacr.measure": ("spacr.measure", "from spacr import measure"),
              "spacr.qt": ("spacr.qt", "from spacr.qt import"),
              "cellpose": ("cellpose",),
              "segment_anything": ("segment_anything",)}
    unchecked = [name for name, spellings in wanted.items()
                 if name not in python_imports
                 and not any(spelling in command for command in scripts
                             for spelling in spellings)]
    assert not unchecked, (
        f"the recipe's tests never import {unchecked}, so a conda package "
        f"missing them would publish")
    assert "spacr-run --list" in scripts
    # It must not RUN `pip check`, which is not the same as not mentioning
    # it: the recipe's comment says in words why it is off, and an earlier
    # version of this line read the whole file and so forbade the
    # explanation along with the command.
    assert not [command for command in scripts if "pip check" in command]
    assert any(test.get("python", {}).get("pip_check") is False
               for test in yaml.safe_load(_recipe_text())["tests"]), (
        "the SAM conda package imports but carries no dist-info, so "
        "`pip_check` has to be off or every build reports it missing")


def test_conda_recipe_preserves_the_license_of_its_pypi_source():
    """The LICENCE of the recipe, which is what this test is named for.

    IT USED TO PIN THE VERSION TO A LITERAL, `== "1.5.0.6"`, AND THAT LITERAL
    WENT STALE ON 2026-09-15 the moment the recipe was moved to 1.5.0.7 --
    which is a thing its own docstring had argued for. It said, correctly,
    that the recipe "builds from a PyPI sdist and carries its sha256, so it
    can only name a version that has actually been published", and that the
    pin lagging `setup.py` is "the NORMAL state between a bump and a
    publish". Both true. Neither is an argument for writing one release's
    number into a test.

    A HARDCODED VERSION IN A TEST IS THE DRIFT IT WARNS ABOUT, one level up:
    it goes red on the correct change and stays green through an incorrect
    one, because it compares the recipe to a constant rather than to
    anything real.

    THE VERSION CONTRACT LIVES IN ONE PLACE NOW:
    `tests/test_packaging_metadata.py::
    test_the_conda_recipe_names_the_version_this_repo_ships`, which compares
    the recipe to `setup.py` and SKIPS while that version is not yet tagged
    -- so it encodes the lag this docstring describes instead of asserting
    one side of it. That test is the one to change if the rule changes.

    What is left here is what the name promises and what nothing else holds:
    the licence and the licence files survive a version move.

    ITEM 1327: they were asserted as the literal "BSD-3-Clause" and "LICENSE",
    and both were WRONG about the package. LICENSE is a BSD-style licence with
    additional noncommercial terms; only the vendored parts of
    LICENSE-BSD-3-Clause are the standard licence. pyproject.toml says so
    (``LicenseRef-spaCR-BSD-3-Clause-Additional-Terms AND BSD-3-Clause``, two
    licence files), so the recipe is compared to IT and not to a literal -
    which is the drift this docstring is otherwise about.
    """
    recipe = yaml.safe_load(_recipe_text())
    from tests.test_packaging_metadata import _toml_loads

    declared = _toml_loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert recipe["about"]["license"] == declared["license"]
    assert list(recipe["about"]["license_file"]) == list(declared["license-files"])
    for name in declared["license-files"]:
        assert (ROOT / name).is_file(), name
    assert str(recipe["context"]["version"]).count(".") >= 2, (
        "the recipe's version is not a release number at all")


def test_conda_forge_bot_tracks_pypi_and_automerge_is_limited_to_versions():
    config = yaml.safe_load(BOT_CONFIG.read_text(encoding="utf-8"))
    assert config["bot"]["automerge"] == "version"
    assert config["bot"]["check_solvable"] is True
    assert config["bot"]["version_updates"]["sources"] == ["pypi"]
    assert config["conda_forge_output_validation"] is True


# ---------------------------------------------------------------------------
# Versions, not just names.
#
# `test_conda_recipe_covers_every_core_dependency` above checks that the run
# list NAMES the same packages as setup.py, and that is all it checked. The
# recipe therefore drifted on versions without anything noticing: when
# instruction 54 raised the cellpose floor to 4.0.7 on 2026-08-08 -- because
# 4.0.1 has a different `CellposeModel.__init__` and spaCR has never been
# developed against it -- the recipe kept saying `>=4.0`. A conda user would
# have resolved to exactly the release the PyPI package refuses.
#
# The rule is one-sided on purpose. A recipe floor ABOVE setup.py's is a
# packaging decision (conda-forge may simply not have the older build); a
# floor BELOW it is spaCR promising support it has withdrawn.
# ---------------------------------------------------------------------------

#: Where conda-forge versions a package differently from PyPI, and why.
#: `opencv-python-headless 4.9.0.80` is a wrapper whose fourth component is
#: the wrapper build, not the OpenCV release; conda-forge ships the library
#: itself as `opencv 4.9.0`, so the two spellings name the same floor.
#: THERE IS NO nvidia-ml-py ROW, and the one that used to sit here was wrong,
#: not merely dead. It read `"pynvml": {"11.450.51": "11.5"}` under the claim
#: that "conda-forge exposes the compatible `pynvml` line as 11.5" -- i.e.
#: that the two names are one project versioned differently. They are not.
#: conda-forge/nvidia-ml-py is NVIDIA's own (home nvidia.com), 25 releases
#: running 11.450.51 ... 13.610.43, the same driver-numbered sequence PyPI
#: serves; conda-forge/pynvml is github.com/gpuopenanalytics/pynvml, the
#: retired wrapper, whose 11.x releases are that wrapper's own implementation
#: and only become a shim over `nvidia-ml-py` at 12.0.0. So `11.5` was not a
#: translation of `11.450.51` into another index -- it was a different
#: package. The recipe names `nvidia-ml-py` with setup.py's own floor and
#: needs no translation; tests/test_dependency_bounds.py::
#: test_the_conda_recipe_names_nvidias_bindings_and_not_the_retired_wrapper
#: is what keeps it from being renamed back.
FLOOR_TRANSLATIONS = {
    "opencv": {"4.9.0.80": "4.9.0", "4.10.0.84": "4.10.0"},
}


def _core_dependency_specifiers(python_specifier):
    """Collect every dependency range active on a recipe-supported environment."""
    environments = [env for env in _environments()
                    if env["python_full_version"] in python_specifier]
    assert environments, "the recipe must admit a supported Python environment"
    tree = ast.parse(SETUP.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "dependencies"
            for target in node.targets
        ):
            out = {}
            for requirement in ast.literal_eval(node.value):
                req = Requirement(requirement)
                if req.marker and not any(req.marker.evaluate(env) for env in environments):
                    continue
                name = _normalise(req.name)
                out.setdefault(_normalise(CONDA_NAMES.get(name, name)), []).append(req.specifier)
            return out
    raise AssertionError("setup.py has no literal dependencies assignment")


def _lower_bound(specifier) -> str | None:
    for clause in specifier:
        if clause.operator in (">=", "=="):
            return clause.version
    return None


def _assert_no_conda_recipe_floor_is_below_declared(run) -> None:
    from packaging.version import Version

    python_rows = [str(entry).split(None, 1)[1] for entry in run
                   if str(entry).split()[0] == "python"]
    assert len(python_rows) == 1
    declared = _core_dependency_specifiers(SpecifierSet(python_rows[0]))

    too_low = []
    for entry in run:
        parts = str(entry).split(None, 1)
        name = _normalise(parts[0])
        if name == "python":
            continue
        specifiers = declared.get(name, ())
        bounds = [_lower_bound(specifier) for specifier in specifiers]
        wanted = max((bound for bound in bounds if bound is not None),
                     key=Version, default=None)
        if wanted is None:
            continue
        wanted = FLOOR_TRANSLATIONS.get(name, {}).get(wanted, wanted)
        if len(parts) == 1:
            too_low.append(
                f"{name}: recipe has no lower bound, setup.py requires "
                f">={wanted}")
            continue
        got = None
        for clause in parts[1].split(","):
            clause = clause.strip()
            if clause.startswith(">="):
                got = clause[2:].strip()
                break
        if got is None:
            too_low.append(
                f"{name}: recipe has no lower bound, setup.py requires "
                f">={wanted}")
            continue
        if Version(got) < Version(wanted):
            too_low.append(
                f"{name}: recipe >={got}, setup.py requires >={wanted}")

    assert not too_low, (
        "conda-forge recipe floors below setup.py's — a conda user would "
        "resolve to a release the PyPI package refuses:\n" + "\n".join(too_low)
    )


def test_no_conda_recipe_floor_is_below_the_one_setup_py_declares():
    recipe = yaml.safe_load(_recipe_text())
    _assert_no_conda_recipe_floor_is_below_declared(
        recipe["requirements"]["run"])


def test_conda_floor_guard_rejects_a_bare_requirement():
    """Removing a conda lower bound must not be mistaken for no work.

    The original loop skipped every one-token entry before consulting
    setup.py, so changing ``shap >=0.47.0,<1.0`` to bare ``shap`` passed.
    """
    recipe = yaml.safe_load(_recipe_text())
    mutated = [
        "shap" if _normalise(str(entry).split()[0]) == "shap" else entry
        for entry in recipe["requirements"]["run"]
    ]
    assert "shap" in mutated
    with pytest.raises(AssertionError, match=r"shap: recipe has no lower bound"):
        _assert_no_conda_recipe_floor_is_below_declared(mutated)
