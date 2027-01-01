#!/usr/bin/env python
"""Fail if the conda-forge recipe would not build the release being made.

WHY THIS EXISTS. The feedstock updates itself: `bot.version_updates.sources`
is `[pypi]` so it watches PyPI, and `bot.automerge: version` merges the
bot's pull request as soon as CI is green. A release reaches conda-forge
with no human step, and this tool does not change that.

IT REPORTS TWO KINDS OF DRIFT, and only one of them blocks.

ENTRY-POINT DRIFT. The bot's PR rewrites `version` and `sha256` and nothing
else, so a console script this package has dropped is still declared by the
recipe long after the module is gone.

DEPENDENCY DRIFT, AND THIS ONE BLOCKS. The bot rewrites nothing else, so a
dependency ADDED to setup.py never reaches the recipe at all. The published
conda 1.6.0.7 opened a project and could neither read nor write it, because
duckdb, pyarrow and zarr were not among its run dependencies; 33 were
missing in all. Nothing in the build notices -- `--no-deps` installs the
package without resolving its metadata, and the recipe's own test section
imports only what it names -- so the package builds, publishes, and fails in
the user's hands. That is the opposite of the entry-point case below: here
being quiet is the expensive error, so a missing package or a range that
disagrees makes this tool exit non-zero.

AND THE ENTRY-POINT PART NEVER BLOCKS, which was established rather than
assumed. The
published package's `info/link.json` carries the recipe's entry points as
INSTALL-TIME metadata: conda writes the wrapper scripts when a user
installs, and nothing imports the module during the build. The recipe's own
test section names five commands and `spacr-run --list`, none of them the
stale ones. So a dropped module does not fail the build, conda-forge keeps
updating, and what ships is a command that raises ModuleNotFoundError when
somebody runs it.

That is worth fixing and is not worth refusing to release over -- blocking
a release to protect a channel that was never going to stall would be the
more expensive error.

    python tools/check_conda_forge_recipe.py            # against this tree
    python tools/check_conda_forge_recipe.py --sdist X  # against an sdist
    python tools/check_conda_forge_recipe.py --recipe conda-forge/recipe/recipe.yaml

The release workflow runs it as a report after the PyPI upload and ignores
its exit code, because the feedstock follows the release rather than
preceding it. The suite is where the non-zero matters.
"""
from __future__ import annotations

import argparse
import ast
import re
import sys
import tarfile
import urllib.request
from email import message_from_string
from pathlib import Path

RECIPE_URL = ("https://raw.githubusercontent.com/conda-forge/"
              "spacr-feedstock/main/recipe/recipe.yaml")
ROOT = Path(__file__).resolve().parent.parent

#: conda-forge's name for a package PyPI spells differently. Both sides are
#: normalised first (case folded, `-`, `_` and `.` made one), so only a real
#: rename belongs here.
CONDA_NAMES = {
    "torch": "pytorch",
    "tables": "pytables",
    "matplotlib": "matplotlib-base",
    "opencv-python-headless": "opencv",
    "duckdb": "python-duckdb",
    "wgpu": "wgpu-py",
}

#: Where conda-forge versions a package differently from PyPI, and why.
#: `opencv-python-headless 4.10.0.84` is a wrapper release whose fourth
#: component is the wrapper's own build; conda-forge ships the library as
#: `opencv 4.10.0`, so the two spellings name the same floor.
FLOOR_TRANSLATIONS = {
    "opencv": {"4.9.0.80": "4.9.0", "4.10.0.84": "4.10.0"},
}

#: Packages setup.py requires that this recipe is not expected to name, each
#: with the reason. The recipe is `noarch: python` -- ONE package for every
#: platform -- so a dependency it lists must exist on every platform
#: conda-forge builds for. Anything that does not is left out and pip remains
#: the complete installation; docs/installation.md says so to users.
ALLOWED_ABSENT = {
    "jax": "no jaxlib for win-64, and jax without it is not usable",
    "jaxlib": "conda-forge has no win-64 build",
    "numpyro": "needs jaxlib, which has no win-64 build",
    "pylibczirw": "conda-forge has no osx-arm64 build",
    "btrack": "conda-forge has no version in the range setup.py requires",
    "torchcam": "conda-forge has no version in the range setup.py requires",
    "piper-tts": "not packaged on conda-forge",
    "samcell": "not packaged on conda-forge",
    "ultrack": "not packaged on conda-forge",
    "win10toast": "Windows only, and this package is one build for every platform",
    "glcontext": "setup.py names it for macOS x86_64 only",
    "cryptography": "setup.py names it for macOS x86_64 only",
}

#: The platforms conda-forge builds this noarch package for, as the values
#: an environment marker is evaluated against. `platform_release` carries a
#: plausible current release because several markers compare against it.
PLATFORMS = {
    "linux-64": {"sys_platform": "linux", "platform_system": "Linux",
                 "platform_machine": "x86_64", "os_name": "posix",
                 "platform_release": "6.8.0"},
    "win-64": {"sys_platform": "win32", "platform_system": "Windows",
               "platform_machine": "AMD64", "os_name": "nt",
               "platform_release": "10"},
    "osx-64": {"sys_platform": "darwin", "platform_system": "Darwin",
               "platform_machine": "x86_64", "os_name": "posix",
               "platform_release": "24.0.0"},
    "osx-arm64": {"sys_platform": "darwin", "platform_system": "Darwin",
                  "platform_machine": "arm64", "os_name": "posix",
                  "platform_release": "24.0.0"},
}


def normalise(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def conda_name(name: str) -> str:
    name = normalise(name)
    return normalise(CONDA_NAMES.get(name, name))


def resolve_context(text: str) -> str:
    """The recipe with its own `context:` values put in place of `${{ x }}`.

    The feedstock writes `python >=${{ python_min }},<3.15` and defines
    `python_min` in `context`. Reading the run list without resolving that
    leaves a version range no parser accepts.
    """
    block = re.search(r"^context:\s*\n((?:[ \t]+\S.*\n|\s*\n)+)", text, re.M)
    if not block:
        return text
    for key, value in re.findall(r"^[ \t]+([A-Za-z_][A-Za-z0-9_]*):\s*\"?([^\"\n]*)\"?\s*$",
                                 block.group(1), re.M):
        text = text.replace("${{ %s }}" % key, value.strip())
    return text


def recipe_run_requirements(text: str, section: str = "run") -> dict:
    """`{conda name: constraint}` from one list of the recipe's requirements.

    Read from the text rather than through a YAML parser so the tool keeps
    working on a recipe whose other sections use conda-forge's own
    `${{ ... }}` forms, and so a commented-out line stays commented out.

    :param section: `run` for what the package requires, `run_constraints`
        for what it only bounds.
    """
    block = re.search(rf"^  {section}:\s*\n((?:(?:[ \t]+[-#].*)?\n)+)", text, re.M)
    if not block:
        return {}
    out = {}
    for line in block.group(1).splitlines():
        entry = line.strip()
        if not entry.startswith("- "):
            continue
        parts = entry[2:].split(None, 1)
        out[normalise(parts[0])] = parts[1].strip() if len(parts) > 1 else ""
    return out


def _dependency_literal(source: str) -> list:
    """setup.py's `dependencies` list, read without importing setup.py."""
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "dependencies"
                for target in node.targets):
            return list(ast.literal_eval(node.value))
    raise SystemExit("setup.py has no literal `dependencies` assignment; "
                     "this tool reads that list and cannot go on without it")


def sdist_requirements(path: Path) -> list:
    """The RELEASE's own `Requires-Dist` lines, from the sdist's metadata.

    Its setup.py would give the same list, but only by running code from the
    archive. PKG-INFO carries the dependencies the release actually declares,
    with the markers already written out, so it is both safer and the thing
    pip will read.
    """
    with tarfile.open(path) as archive:
        for name in archive.getnames():
            if name.count("/") == 1 and name.endswith("/PKG-INFO"):
                handle = archive.extractfile(name)
                if handle is not None:
                    metadata = message_from_string(
                        handle.read().decode("utf-8", "replace"))
                    found = metadata.get_all("Requires-Dist") or []
                    if found:
                        return list(found)
    return []


def pythons_the_recipe_supports(constraint: str) -> list:
    """The Python minor versions the recipe's own `python` range admits."""
    from packaging.specifiers import SpecifierSet

    allowed = SpecifierSet(constraint) if constraint else SpecifierSet("")
    return [f"3.{minor}" for minor in range(8, 20)
            if f"3.{minor}.0" in allowed]


def _environments(pythons: list) -> list:
    base = {"implementation_name": "cpython",
            "platform_python_implementation": "CPython"}
    return [(platform, python, dict(base, **values,
                                    python_version=python,
                                    python_full_version=python + ".0"))
            for platform, values in PLATFORMS.items() for python in pythons]


def _clauses(specifier, name: str) -> str:
    """A version range written one way, so two spellings can be compared."""
    translations = FLOOR_TRANSLATIONS.get(name, {})
    return ",".join(sorted(
        clause.operator + translations.get(clause.version, clause.version)
        for clause in specifier))


def dependency_gap(requirements: list, recipe_text: str) -> dict:
    """What the recipe would not install, per platform.

    `required` is every package an environment marker admits somewhere in
    the recipe's own platform and Python matrix, which is the whole of what
    a `noarch` package has to carry -- except a package the recipe BOUNDS in
    `run_constraints` rather than requiring, which is how spaCR keeps a
    package optional that it can run without. `wgpu-py` is bounded that way,
    because the True 3D view falls back to OpenGL or the CPU; requiring it
    would make the package uninstallable where conda-forge has no build.
    """
    from packaging.requirements import Requirement
    from packaging.specifiers import SpecifierSet

    run = recipe_run_requirements(recipe_text)
    bound = recipe_run_requirements(recipe_text, "run_constraints")
    pythons = pythons_the_recipe_supports(run.get("python", ""))
    parsed = [Requirement(text) for text in requirements]

    wanted, where = {}, {}
    for platform, _python, env in _environments(pythons):
        for requirement in parsed:
            if requirement.marker and not requirement.marker.evaluate(env):
                continue
            name = conda_name(requirement.name)
            wanted.setdefault(name, set()).add(
                _clauses(requirement.specifier, name))
            where.setdefault(name, set()).add(platform)

    missing, differs, bounded = {}, {}, {}
    for name, ranges in sorted(wanted.items()):
        if name == "python" or name in ALLOWED_ABSENT:
            continue
        where_named = run if name in run else bound
        if name not in where_named:
            missing[name] = (sorted(where[name]), sorted(ranges))
            continue
        theirs = (_clauses(SpecifierSet(where_named[name]), name)
                  if where_named[name] else "")
        if theirs not in ranges:
            differs[name] = (theirs, sorted(ranges))
        elif name in bound and name not in run:
            bounded[name] = theirs

    extra = sorted(name for name in run
                   if name != "python" and name not in wanted)
    return {"pythons": pythons, "missing": missing, "differs": differs,
            "extra": extra, "bounded": bounded, "allowed": sorted(
                name for name in wanted if name in ALLOWED_ABSENT)}


def report_dependencies(gap: dict) -> bool:
    """Print the dependency part. True when a conda install would be broken."""
    print(f"\ndependencies, for python {', '.join(gap['pythons'])} on "
          f"{', '.join(PLATFORMS)}:")
    if gap.get("bounded"):
        print("  bounded rather than required, so a user can run without it: "
              + ", ".join(f"{name} {where}"
                          for name, where in sorted(gap["bounded"].items())))
    if gap["allowed"]:
        print(f"  left out on purpose ({len(gap['allowed'])}): "
              f"{', '.join(gap['allowed'])}")
    if gap["extra"]:
        print("\nThe recipe requires packages setup.py does not. Not a break "
              "for a user, who simply gets more than they need:")
        for name in gap["extra"]:
            print(f"    {name}")
    if not (gap["missing"] or gap["differs"]):
        print("  OK -- every dependency setup.py declares is in the run list, "
              "in the same range")
        return False
    if gap["missing"]:
        print("\nCONDA USERS WILL NOT GET THESE PACKAGES. setup.py requires "
              "each, the recipe's run list names none of them, and `--no-deps` "
              "means the build cannot notice:")
        for name, (platforms, ranges) in sorted(gap["missing"].items()):
            print(f"    {name} {' / '.join(ranges)}"
                  f"   (needed on {', '.join(platforms)})")
    if gap["differs"]:
        print("\nThe same package is required in a different range:")
        for name, (theirs, ranges) in sorted(gap["differs"].items()):
            print(f"    {name}: setup.py {' / '.join(ranges) or 'any'}  "
                  f"recipe {theirs or 'any'}")
    print("\nTHE FIX is a pull request to conda-forge/spacr-feedstock editing "
          "recipe/recipe.yaml, and the same edit to conda-forge/recipe/"
          "recipe.yaml here. A package that cannot be on every platform goes "
          "in ALLOWED_ABSENT with its reason instead, and into the conda "
          "section of docs/installation.md.")
    return True

ENTRY = re.compile(r"-\s+([A-Za-z0-9_-]+)\s*=\s*([A-Za-z0-9_.]+):([A-Za-z0-9_]+)")


def recipe_entry_points(text: str) -> dict:
    block = re.search(r"entry_points:\s*\n((?:\s+-\s+.*\n)+)", text)
    if not block:
        return {}
    return {m.group(1): f"{m.group(2)}:{m.group(3)}"
            for m in ENTRY.finditer(block.group(1))}


def setup_entry_points(text: str) -> dict:
    block = re.search(r"'console_scripts'\s*:\s*\[(.*?)\]", text, re.S)
    if not block:
        return {}
    return dict(re.findall(
        r"'([A-Za-z0-9_-]+)\s*=\s*([A-Za-z0-9_.]+:[A-Za-z0-9_]+)'",
        block.group(1)))


def _named(dotted: str) -> set:
    """The dotted name, plus the PACKAGE name when it is an `__init__`.

    `spacr = spacr.qt:run` imports the package `spacr.qt`, which lives in
    `spacr/qt/__init__.py`. Stripping only the suffix gives
    `spacr.qt.__init__`, so every package entry point read as missing and
    the checker would have blocked releases it should have passed.
    """
    if dotted.endswith(".__init__"):
        return {dotted, dotted[: -len(".__init__")]}
    return {dotted}


def modules_in_tree(root: Path) -> set:
    found = set()
    for path in root.rglob("spacr/**/*.py"):
        found |= _named(str(path.relative_to(root)).replace("/", ".")[:-3])
    return found


def modules_in_sdist(path: Path) -> set:
    found = set()
    with tarfile.open(path) as archive:
        for name in archive.getnames():
            parts = name.split("/", 1)
            if len(parts) == 2 and parts[1].endswith(".py"):
                found |= _named(parts[1][:-3].replace("/", "."))
    return found


def setup_py_in_sdist(path: Path) -> str:
    """The RELEASE's own setup.py, not this working tree's.

    Comparing a released sdist against the tree's setup.py reports drift
    that is not real for that release -- which is how a checker teaches
    people to ignore it."""
    with tarfile.open(path) as archive:
        for name in archive.getnames():
            if name.count("/") == 1 and name.endswith("/setup.py"):
                handle = archive.extractfile(name)
                if handle is not None:
                    return handle.read().decode("utf-8", "replace")
    return ""


def entry_point_report(recipe_text: str, where: str, args) -> None:
    """The entry-point part. Reported, never blocking -- see the docstring."""
    declared = recipe_entry_points(recipe_text)
    if not declared:
        print(f"the recipe at {where} declares no entry points; "
              f"nothing can drift")
        return

    if args.sdist:
        available = modules_in_sdist(Path(args.sdist))
        subject = args.sdist
    else:
        available = modules_in_tree(ROOT)
        subject = "the working tree"

    broken = {name: target for name, target in declared.items()
              if target.split(":")[0] not in available}
    source = (setup_py_in_sdist(Path(args.sdist)) if args.sdist
              else (ROOT / "setup.py").read_text(encoding="utf-8"))
    ours = setup_entry_points(source or (ROOT / "setup.py").read_text(encoding="utf-8"))
    absent = {k: v for k, v in ours.items() if k not in declared}
    disagree = {k: (ours[k], declared[k])
                for k in set(ours) & set(declared) if ours[k] != declared[k]}

    print(f"checked against: {subject}")
    print(f"  entry points the recipe declares: {len(declared)}")
    print(f"  console scripts setup.py declares: {len(ours)}")

    if not (broken or absent or disagree):
        print("  OK -- the recipe declares the commands this release has")
        return

    # REPORTED, NEVER BLOCKING -- see the module docstring. The build does
    # not import these modules, so none of what follows can stop a release.

    if broken:
        print("\nCONDA USERS WILL GET BROKEN COMMANDS. The recipe declares "
              "these, conda will create a wrapper for each at install time, "
              "and the module behind them is not in this release:")
        for name, target in sorted(broken.items()):
            print(f"    {name} = {target}")
    if absent:
        print("\nConda users would not get these commands:")
        for name, target in sorted(absent.items()):
            print(f"    {name} = {target}")
    if disagree:
        print("\nThe same command points at different code:")
        for name, (mine, theirs) in sorted(disagree.items()):
            print(f"    {name}: setup.py {mine}  recipe {theirs}")

    print("\nTHE FIX is a pull request to conda-forge/spacr-feedstock "
          "editing recipe/recipe.yaml. It can land before or after the "
          "version bump -- conda-forge keeps updating either way, so this "
          "is about what the commands DO rather than about the channel "
          "falling behind.")
    print("\n(Not blocking. The conda build does not import these modules, "
          "so none of the above can fail it.)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdist", help="check against this sdist instead of "
                                        "the working tree")
    parser.add_argument("--recipe", help="a local recipe instead of fetching "
                                         "the one conda-forge has")
    args = parser.parse_args()

    if args.recipe:
        recipe_text = Path(args.recipe).read_text(encoding="utf-8")
        where = args.recipe
    else:
        with urllib.request.urlopen(RECIPE_URL, timeout=60) as response:
            recipe_text = response.read().decode("utf-8")
        where = RECIPE_URL
    recipe_text = resolve_context(recipe_text)

    print(f"recipe:  {where}")
    entry_point_report(recipe_text, where, args)

    # The dependency part runs whatever the entry points say, and it is the
    # part that decides the exit code.
    if args.sdist:
        requirements = sdist_requirements(Path(args.sdist))
        if not requirements:
            print("\nthe sdist carries no Requires-Dist metadata; "
                  "dependencies not checked")
            return 0
    else:
        requirements = _dependency_literal(
            (ROOT / "setup.py").read_text(encoding="utf-8"))
    return 1 if report_dependencies(
        dependency_gap(requirements, recipe_text)) else 0


if __name__ == "__main__":
    sys.exit(main())
