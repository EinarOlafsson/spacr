"""1316: the dependency half of ``tools/check_conda_forge_recipe.py``.

The published conda 1.6.0.7 opened a project and could neither read nor
write it: duckdb, pyarrow and zarr were not among its run dependencies, and
33 were missing in all. conda-forge's bot rewrites `version` and `sha256`
and nothing else, so a dependency added to setup.py never reaches the
recipe, and nothing in the build notices -- `--no-deps` installs the package
without resolving its metadata.

`tests/test_conda_forge_recipe.py` asks the tool whether THE RECIPE IN THIS
REPOSITORY is complete. This file asks whether THE TOOL still answers that
question correctly, which is a different thing and the one that rots
quietly: a checker that has stopped checking passes everything.

Offline. Every case starts from the stored copy at
`conda-forge/recipe/recipe.yaml` and edits it in memory.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
RECIPE = ROOT / "conda-forge" / "recipe" / "recipe.yaml"
SETUP = ROOT / "setup.py"


@pytest.fixture(scope="module")
def tool():
    spec = importlib.util.spec_from_file_location(
        "check_conda_forge_recipe", ROOT / "tools/check_conda_forge_recipe.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def requirements(tool):
    return tool._dependency_literal(SETUP.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def recipe(tool):
    return tool.resolve_context(RECIPE.read_text(encoding="utf-8"))


def _without(recipe: str, name: str) -> str:
    """The recipe with one run dependency taken out, as the bot would leave it."""
    lines = [line for line in recipe.splitlines(True)
             if line.strip().split(None, 2)[1:2] != [name]
             or not line.strip().startswith("- ")]
    assert len(lines) == len(recipe.splitlines(True)) - 1, (
        f"{name} is not a single run dependency of the stored recipe")
    return "".join(lines)


def test_the_stored_recipe_passes(tool, requirements, recipe):
    gap = tool.dependency_gap(requirements, recipe)
    assert not gap["missing"] and not gap["differs"]


@pytest.mark.parametrize("name", ["python-duckdb", "pyarrow", "zarr"])
def test_the_1607_break_is_caught(tool, requirements, recipe, name):
    """The three that made a conda project unreadable, one at a time."""
    gap = tool.dependency_gap(requirements, _without(recipe, name))
    assert name in gap["missing"], (
        f"a recipe without {name} is the 1.6.0.7 package, and this reports "
        f"it complete")
    platforms, ranges = gap["missing"][name]
    assert set(platforms) == set(tool.PLATFORMS), (
        f"{name} is needed on every platform; the report names {platforms}")
    assert ranges and all(range_ for range_ in ranges), (
        "the report gives no version range to put in the recipe")


def test_a_narrower_range_is_caught(tool, requirements, recipe):
    """A range nobody updated is as bad as a name nobody added.

    The cellpose floor went to 4.0.7 because 4.0.1 has a different
    `CellposeModel.__init__`; a recipe left at `>=4.0` resolves a conda user
    to the release the PyPI package refuses.
    """
    mutated = recipe.replace("- cellpose >=4.0.7,<5.0", "- cellpose >=4.0,<5.0")
    assert mutated != recipe
    gap = tool.dependency_gap(requirements, mutated)
    assert "cellpose" in gap["differs"]
    theirs, ours = gap["differs"]["cellpose"]
    assert theirs == "<5.0,>=4.0" and ours == ["<5.0,>=4.0.7"]


def test_a_renamed_package_is_matched_and_not_reported_missing(tool, requirements, recipe):
    """conda-forge's own spellings: pytorch, pytables, opencv, wgpu-py, ...

    Reading `torch` as absent because the recipe says `pytorch` would bury
    the real findings in a list of false ones, which is how a checker gets
    switched off.
    """
    gap = tool.dependency_gap(requirements, recipe)
    for pypi, conda in tool.CONDA_NAMES.items():
        assert pypi not in gap["missing"], (
            f"{pypi} reported missing although the recipe names it {conda}")
        assert conda not in gap["missing"]


def test_what_conda_forge_cannot_provide_is_allowed_with_a_reason(tool, requirements, recipe):
    gap = tool.dependency_gap(requirements, recipe)
    assert gap["allowed"], "nothing is being excused, which cannot be right"
    for name in gap["allowed"]:
        assert tool.ALLOWED_ABSENT[name].strip(), (
            f"{name} is excused with no reason written down")
        assert name not in gap["missing"]


def test_the_exit_code_is_the_dependency_answer(tool, requirements, recipe, capsys):
    """Non-zero for dependencies, which the entry-point half never causes."""
    assert tool.report_dependencies(
        tool.dependency_gap(requirements, _without(recipe, "zarr"))) is True
    assert tool.report_dependencies(
        tool.dependency_gap(requirements, recipe)) is False
    capsys.readouterr()


def test_the_python_window_comes_from_the_recipe(tool, recipe):
    """3.9 in a written-down list is what hid the 33 in the first place."""
    run = tool.recipe_run_requirements(recipe)
    assert tool.pythons_the_recipe_supports(run["python"]) == [
        "3.11", "3.12", "3.13", "3.14"]
    assert tool.pythons_the_recipe_supports(">=3.10,<3.12") == ["3.10", "3.11"]


def test_the_context_values_are_resolved(tool):
    """`python >=${{ python_min }},<3.15` is not a version range until it is."""
    resolved = tool.resolve_context(RECIPE.read_text(encoding="utf-8"))
    assert "${{ python_min }}" not in resolved
    assert tool.recipe_run_requirements(resolved)["python"].startswith(">=3.1")


def test_a_bounded_package_is_not_reported_missing(tool, requirements, recipe):
    """`run_constraints` keeps a package optional, and that is not a gap.

    spaCR runs without `wgpu-py`: the True 3D view falls back to OpenGL or
    the CPU, `pip uninstall wgpu rendercanvas` is supported, and a hard run
    dependency would make the package uninstallable where conda-forge has no
    build. Reading the run list alone reports it missing, which is how a
    correct recipe gets "fixed" into requiring it.
    """
    gap = tool.dependency_gap(requirements, recipe)
    assert "wgpu-py" in gap["bounded"] and "wgpu-py" not in gap["missing"]
    assert gap["bounded"]["wgpu-py"] == "<0.33,>=0.25"
    # and it is still held to setup.py's range
    narrowed = recipe.replace("- wgpu-py >=0.25,<0.33", "- wgpu-py >=0.25,<0.30")
    assert narrowed != recipe
    assert "wgpu-py" in tool.dependency_gap(requirements, narrowed)["differs"]
    # a package bounded but never required by setup.py is not bounded at all
    assert "segment-anything" not in gap["bounded"]


def test_an_sdist_is_read_from_its_own_metadata(tool, tmp_path):
    """``--sdist`` must describe THAT release, not this working tree.

    PKG-INFO carries the dependencies the release declares, markers written
    out, and it is what pip itself reads. Running the archive's setup.py to
    get the same list would mean executing code out of a downloaded file.
    """
    import tarfile

    metadata = ("Metadata-Version: 2.4\nName: spacr\nVersion: 9.9.9\n"
                "Requires-Dist: duckdb<3,>=1.5.1\n"
                "Requires-Dist: win10toast>=0.9; platform_system == \"Windows\"\n"
                "\nA release that is not this tree.\n")
    path = tmp_path / "spacr-9.9.9.tar.gz"
    info = tmp_path / "PKG-INFO"
    info.write_text(metadata, encoding="utf-8")
    with tarfile.open(path, "w:gz") as archive:
        archive.add(info, arcname="spacr-9.9.9/PKG-INFO")

    assert tool.sdist_requirements(path) == [
        "duckdb<3,>=1.5.1",
        'win10toast>=0.9; platform_system == "Windows"']
    # And an archive with no metadata gives nothing rather than this tree's
    # list, which would report a release as checked when it was not.
    bare = tmp_path / "bare.tar.gz"
    with tarfile.open(bare, "w:gz") as archive:
        archive.add(info, arcname="spacr-9.9.9/setup.py")
    assert tool.sdist_requirements(bare) == []


def test_the_installer_guide_names_what_conda_leaves_out(tool):
    """A user who installs with conda has to be able to read what is absent.

    Only the packages conda-forge cannot provide. `glcontext` and
    `cryptography` are excused for a different reason -- setup.py names them
    for Intel macOS alone, so pip does not install them anywhere else either
    and there is nothing for a conda user to miss.
    """
    guide = (ROOT / "docs/source/installer_guide.rst").read_text(encoding="utf-8")
    section = guide[guide.index("Conda-forge installation"):]
    section = section[:section.index("Python 3.15 on Linux")]
    unnamed = [name for name, reason in tool.ALLOWED_ABSENT.items()
               if "macOS x86_64 only" not in reason
               and name.split("-")[0] not in section.lower()]
    assert not unnamed, (
        f"the installer guide does not say that conda leaves out {unnamed}")


def test_a_commented_out_dependency_does_not_count(tool, requirements, recipe):
    """Commenting a line out is how a dependency gets dropped by hand."""
    mutated = recipe.replace("    - zarr >=3.0.8,<4", "    # - zarr >=3.0.8,<4")
    assert mutated != recipe
    assert "zarr" in tool.dependency_gap(requirements, mutated)["missing"]
