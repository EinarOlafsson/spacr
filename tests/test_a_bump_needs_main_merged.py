"""A version is raised only on a checkout that holds everything ``main`` holds.

1.6.0.6 was raised on a nightly that lacked three commits of the 1.6.0.5
release run, so its push to ``main`` would have been refused.
"""
from __future__ import annotations

import os
import importlib.util
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


def _release():
    """``packaging/release.py`` as a module."""
    spec = importlib.util.spec_from_file_location("release_helper_main", ROOT / "packaging" / "release.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _git(folder, *arguments):
    """One git command, with an author of its own."""
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.org", *arguments],
                          cwd=folder, check=True, capture_output=True, text=True).stdout.strip()


def _commit(folder, name):
    """One commit that adds a file."""
    (folder / name).write_text(name, encoding="utf-8")
    _git(folder, "add", name)
    _git(folder, "commit", "-q", "-m", f"add {name}")


@pytest.fixture
def checkouts(tmp_path):
    """A remote with ``main`` and a checkout of ``nightly`` one commit ahead."""
    work = tmp_path / "work"
    work.mkdir()
    _git(work, "init", "-q", "-b", "main")
    _commit(work, "first")
    _git(tmp_path, "clone", "-q", "--bare", str(work), "remote.git")
    _git(work, "remote", "add", "origin", str(tmp_path / "remote.git"))
    _git(work, "checkout", "-q", "-b", "nightly")
    _commit(work, "work-on-nightly")
    return work, tmp_path / "remote.git"


def test_a_bump_is_refused_until_main_is_merged(checkouts, tmp_path):
    work, remote = checkouts
    check = _release().require_main_merged
    assert check(work) == "origin/main is merged"
    other = tmp_path / "automation"
    _git(tmp_path, "clone", "-q", "-b", "main", str(remote), str(other))
    _commit(other, "doi-of-the-release")
    _git(other, "push", "-q", "origin", "main")
    with pytest.raises(ValueError, match="Merge it first: git merge origin/main") as error:
        check(work)
    assert "add doi-of-the-release" in str(error.value) and "work-on-nightly" not in str(error.value)
    _git(work, "merge", "-q", "--no-edit", "origin/main")
    assert check(work) == "origin/main is merged"


def test_without_a_network_the_last_known_main_counts(checkouts):
    work, remote = checkouts
    check = _release().require_main_merged
    check(work)
    remote.rename(remote.with_name("gone.git"))
    assert check(work) == "origin/main is merged (last known state, no network)"


def test_a_folder_without_git_or_main_is_not_refused(tmp_path):
    check = _release().require_main_merged
    alone = tmp_path / "alone"
    alone.mkdir()
    _git(alone, "init", "-q", "-b", "nightly")
    _commit(alone, "first")
    assert "main not compared" in check(alone)
    assert "            found = require_main_merged(" in (
        ROOT / "packaging" / "release.py").read_text(encoding="utf-8"), "the command asks it"


def _bump(folder, version, *more):
    """``packaging/release.py bump`` in ``folder``, with git refused."""
    import subprocess
    import sys

    stub = folder / "no-git"
    stub.mkdir()
    (stub / "git").write_text("#!/bin/sh\necho 'git was called' >&2\nexit 9\n", encoding="utf-8")
    (stub / "git").chmod(0o755)
    return subprocess.run(
        [sys.executable, str(ROOT / "packaging" / "release.py"), "bump", version, *more,
         "--setup", str(folder / "setup.py"), "--citation", str(folder / "CITATION.cff"),
         "--package-version", str(folder / "_version.py")],
        capture_output=True, text=True, env={**os.environ, "PATH": f"{stub}:{os.environ['PATH']}"})


def _release_files(folder, version):
    """A folder with the three files a bump rewrites."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "setup.py").write_text(f'VERSION = "{version}"\n', encoding="utf-8")
    (folder / "_version.py").write_text(f'__version__ = "{version}"\n', encoding="utf-8")
    (folder / "CITATION.cff").write_text(
        f'cff-version: 1.2.0\nversion: "{version}"\ndate-released: "2026-01-01"\n'
        'doi: "10.5281/zenodo.21343316"\nidentifiers:\n  - type: doi\n'
        '    value: "10.5281/zenodo.21343316"\n    description: "Version DOI: pending for '
        f'spaCR {version}."\n', encoding="utf-8")


def test_a_resumed_release_does_not_reach_for_git(tmp_path):
    """--allow-current with the version that is already there raises nothing, so main is not fetched."""
    _release_files(tmp_path / "resumed", "1.6.0.7")
    done = _bump(tmp_path / "resumed", "1.6.0.7", "--allow-current")
    assert done.returncode == 0, done.stdout + done.stderr
    assert "git was called" not in done.stderr
    assert "1.6.0.7" in done.stdout


def test_a_raised_version_is_still_refused_when_main_is_ahead(checkouts, tmp_path):
    """A bump that raises the version asks git, and ends with 1 while main holds commits this branch lacks."""
    import sys

    work, remote = checkouts
    other = tmp_path / "automation"
    _git(tmp_path, "clone", "-q", "-b", "main", str(remote), str(other))
    _commit(other, "doi-of-the-release")
    _git(other, "push", "-q", "origin", "main")
    _release_files(work, "1.6.0.7")
    done = subprocess.run(
        [sys.executable, str(ROOT / "packaging" / "release.py"), "bump", "1.6.0.8",
         "--setup", str(work / "setup.py"), "--citation", str(work / "CITATION.cff"),
         "--package-version", str(work / "_version.py")], capture_output=True, text=True)
    assert done.returncode == 1 and "Merge it first" in done.stderr
    assert (work / "setup.py").read_text(encoding="utf-8").strip() == 'VERSION = "1.6.0.7"'
