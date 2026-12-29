"""A version is raised only on a checkout that holds everything ``main`` holds.

1.6.0.6 was raised on a nightly that lacked three commits of the 1.6.0.5
release run, so its push to ``main`` would have been refused.
"""
from __future__ import annotations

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
    assert '"bump":\n        found = require_main_merged(' in (
        ROOT / "packaging" / "release.py").read_text(encoding="utf-8"), "the command asks it"
