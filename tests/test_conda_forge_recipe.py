"""Contracts for the one-time conda-forge recipe and update-bot setup."""

from __future__ import annotations

import ast
import re
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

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


#: Split by complementary markers in setup.py, and left out of the recipe on
#: purpose: the recipe's own comment gives the reason.
OMITTED_MARKED_SPLITS = {"numba", "llvmlite"}

#: Every platform and Python the package claims, for deciding whether a
#: marker split covers all of them. 3.9 stays in this list after the 1.6.0.0
#: floor raise on purpose: setup.py still gates its duckdb/zarr/jax/... block
#: with ``python_version >= "3.10"`` and the noarch recipe has never carried
#: that block. Dropping 3.9 here would turn every one of those markers into
#: "core" and demand ~35 new recipe entries; widening the recipe is its own
#: decision, not a side effect of the floor.
_ENVIRONMENTS = [
    {"sys_platform": platform, "platform_system": system, "platform_machine": machine,
     "python_version": python, "python_full_version": python + ".0",
     "os_name": "nt" if platform == "win32" else "posix",
     "implementation_name": "cpython", "platform_python_implementation": "CPython"}
    for platform, system, machines in (("linux", "Linux", ("x86_64", "aarch64")),
                                       ("darwin", "Darwin", ("x86_64", "arm64")),
                                       ("win32", "Windows", ("AMD64", "ARM64")))
    for machine in machines
    for python in ("3.9", "3.10", "3.11", "3.12", "3.13", "3.14")
]


def _normalise(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _core_dependency_names() -> set[str]:
    tree = ast.parse(SETUP.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "dependencies"
            for target in node.targets
        ):
            requirements = ast.literal_eval(node.value)
            # A REQUIREMENT WITH AN ENVIRONMENT MARKER IS NOT EXPECTED IN
            # THE RECIPE. `win10toast` is declared
            # `platform_system == "Windows"`, and this recipe is
            # `noarch: python` -- one package for every platform, with no way
            # to express the marker. Listing it would make a Windows-only
            # toast library a hard runtime dependency on Linux and macOS,
            # where it does not build.
            #
            # A NAME SPLIT INTO COMPLEMENTARY MARKERS IS STILL A CORE
            # DEPENDENCY when the halves together cover every platform and
            # Python: numpy and opencv carry an Intel-Mac ceiling for pip's
            # torch 2.2.2 and are needed everywhere, so the recipe lists the
            # unconditional range. numba and llvmlite are split the same way
            # and omitted from the recipe on purpose (see its comment).
            parsed = [Requirement(requirement) for requirement in requirements]
            names = {_normalise(r.name) for r in parsed if not r.marker}
            split = {}
            for r in parsed:
                if r.marker:
                    split.setdefault(_normalise(r.name), []).append(r.marker)
            names.update(
                name for name, markers in split.items()
                if name not in OMITTED_MARKED_SPLITS
                and all(any(m.evaluate(env) for m in markers) for env in _ENVIRONMENTS))
            return names
    raise AssertionError("setup.py has no literal dependencies assignment")


def test_conda_recipe_covers_every_core_dependency():
    recipe = yaml.safe_load(RECIPE.read_text(encoding="utf-8"))
    run = recipe["requirements"]["run"]
    conda_names = {
        _normalise(str(requirement).split()[0])
        for requirement in run
        if not str(requirement).startswith("python ")
    }
    expected = {
        _normalise(CONDA_NAMES.get(name, name))
        for name in _core_dependency_names()
    }
    assert conda_names == expected | CONDA_APPLICATION_DEPENDENCIES


def test_conda_recipe_is_noarch_and_uses_a_verified_pypi_archive():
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
    recipe = yaml.safe_load(RECIPE.read_text(encoding="utf-8"))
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
    assert {"spacr.measure", "spacr.qt", "cellpose", "segment_anything"} <= (
        python_imports
    )
    assert "spacr-run --list" in scripts
    assert "pip check" not in RECIPE.read_text(encoding="utf-8")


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
    the licence and the licence file survive a version move.
    """
    recipe = yaml.safe_load(RECIPE.read_text(encoding="utf-8"))
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert recipe["about"]["license"] == project["license"]
    assert recipe["about"]["license_file"] == project["license-files"]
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
    versions = {env["python_version"] for env in _ENVIRONMENTS} | {"3.15"}
    environments = [
        dict(env, python_version=version, python_full_version=version + ".0")
        for env in _ENVIRONMENTS if env["python_version"] == "3.9"
        for version in versions if version + ".0" in python_specifier
    ]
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
    recipe = yaml.safe_load(RECIPE.read_text(encoding="utf-8"))
    _assert_no_conda_recipe_floor_is_below_declared(
        recipe["requirements"]["run"])


def test_conda_floor_guard_rejects_a_bare_requirement():
    """Removing a conda lower bound must not be mistaken for no work.

    The original loop skipped every one-token entry before consulting
    setup.py, so changing ``shap >=0.47.0,<1.0`` to bare ``shap`` passed.
    """
    recipe = yaml.safe_load(RECIPE.read_text(encoding="utf-8"))
    mutated = [
        "shap" if _normalise(str(entry).split()[0]) == "shap" else entry
        for entry in recipe["requirements"]["run"]
    ]
    assert "shap" in mutated
    with pytest.raises(AssertionError, match=r"shap: recipe has no lower bound"):
        _assert_no_conda_recipe_floor_is_below_declared(mutated)
