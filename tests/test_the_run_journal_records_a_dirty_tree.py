"""What the run journal records about the code that produced a run.

Both functions here exist so a run can be traced back to the exact source that
made it. The uncovered paths are the ones that matter most for that: a working
tree with uncommitted edits, and a distribution whose metadata will not name
itself. A journal that recorded a clean commit for a dirty tree would point a
future reader at code that never ran.
"""
from __future__ import annotations

import importlib.metadata
import subprocess
import types

import pytest


# ---------------------------------------------------------------------------
# _git_hash — the dirty marker
# ---------------------------------------------------------------------------

class _Result:
    def __init__(self, stdout="", returncode=0):
        self.stdout = stdout
        self.returncode = returncode
        self.stderr = ""


def _git_answers(monkeypatch, *, head, status):
    """Make the two git calls answer with ``head`` and ``status``."""
    from spacr import run_journal

    def fake_run(argv, *_args, **_kwargs):
        if "rev-parse" in argv:
            return head
        return status

    monkeypatch.setattr(run_journal.subprocess, "run", fake_run)


@pytest.mark.parametrize("status, expected", [
    # THE POINT OF THE WHOLE FUNCTION. A journal that recorded a bare commit
    # hash for a tree with uncommitted changes would send a future reader to
    # code that never ran -- and this repository's own working tree is dirty
    # most of the time, so the marker is the common case rather than the
    # rare one.
    pytest.param(" M spacr/measure.py\n", "abc1234+dirty",
                 id="edits-are-recorded-as-dirty"),
    # The other side, so the marker above is visibly conditional.
    pytest.param("\n", "abc1234", id="clean-is-the-bare-hash"),
])
def test_a_working_tree_is_recorded_as_dirty_only_when_it_has_edits(
        monkeypatch, status, expected):
    from spacr.run_journal import _git_hash

    _git_answers(monkeypatch, head=_Result("abc1234\n"),
                 status=_Result(status))

    assert _git_hash() == expected


def test_a_tree_that_is_not_a_checkout_records_nothing(monkeypatch):
    """A non-zero rev-parse is None, not an empty string.

    An installed wheel is not a checkout, and "" would be written into the
    journal as though a hash had been read and had come back blank.
    """
    from spacr.run_journal import _git_hash

    _git_answers(monkeypatch,
                 head=_Result("", returncode=128), status=_Result(""))

    assert _git_hash() is None


def test_a_git_that_will_not_run_records_nothing(monkeypatch):
    """The except: no git on PATH is an ordinary state, not a failed run."""
    from spacr import run_journal

    def refuse(*_args, **_kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(run_journal.subprocess, "run", refuse)

    assert run_journal._git_hash() is None


# ---------------------------------------------------------------------------
# _installed_packages — a distribution that will not name itself
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _uncached():
    """``_installed_packages`` is lru_cached, so every test must start cold.

    Without this the first test's answer is returned to every later one, and
    they pass or fail depending on collection order -- which is exactly the
    kind of test that goes green while measuring nothing.
    """
    from spacr.run_journal import _installed_packages

    _installed_packages.cache_clear()
    yield
    _installed_packages.cache_clear()


class _Dist:
    def __init__(self, name, version="1.0"):
        self.metadata = {"Name": name} if name is not None else {}
        self.version = version


def test_a_distribution_with_no_name_is_passed_over(monkeypatch):
    """Arc 177 -> 175: the loop goes round rather than keying on "".

    A broken or partially-installed dist-info has no Name, and it is common
    enough in a long-lived conda environment. Keying on the empty string would
    put an entry called "" in the journal, and the next such dist would
    overwrite it -- so the count of packages would silently depend on how many
    were broken.
    """
    from spacr import run_journal

    monkeypatch.setattr(
        run_journal.importlib.metadata, "distributions",
        lambda: [_Dist("numpy", "2.0.0"), _Dist(None), _Dist("  "),
                 _Dist("Pillow", "11.0.0")])

    packages = run_journal._installed_packages()

    assert packages == {"numpy": "2.0.0", "pillow": "11.0.0"}
    assert "" not in packages


def test_a_distribution_with_no_version_is_recorded_as_unknown(monkeypatch):
    """"unknown" rather than None, so the journal is JSON-safe and readable."""
    from spacr import run_journal

    monkeypatch.setattr(
        run_journal.importlib.metadata, "distributions",
        lambda: [_Dist("weird-package", None)])

    assert run_journal._installed_packages() == {"weird-package": "unknown"}


def test_names_are_normalised_and_sorted(monkeypatch):
    """The normalisation the docstring promises, which makes lookups stable."""
    from spacr import run_journal

    monkeypatch.setattr(
        run_journal.importlib.metadata, "distributions",
        lambda: [_Dist("Zope_Interface", "5.0"), _Dist("Aaa_Bbb", "1.0")])

    packages = run_journal._installed_packages()

    assert list(packages) == ["aaa-bbb", "zope-interface"]


def test_an_environment_that_cannot_be_enumerated_records_nothing(monkeypatch):
    """The except: a warning and an empty dict, never a failed run.

    The journal is written beside a run that has already finished. Losing the
    package list is a gap in the record; raising would lose the record.
    """
    from spacr import run_journal

    def refuse():
        raise RuntimeError("the metadata directory is unreadable")

    monkeypatch.setattr(run_journal.importlib.metadata, "distributions", refuse)

    assert run_journal._installed_packages() == {}


# ---------------------------------------------------------------------------
# _code_state — what counts as changed code (item 1285), in a real checkout
# ---------------------------------------------------------------------------

@pytest.fixture
def checkout(tmp_path, monkeypatch):
    """A git repository with a ``spacr`` package, taken for the running checkout."""
    import spacr

    def git(*words):
        subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c",
                        "user.email=t@example.org", "-c", "commit.gpgsign=false", *words],
                       check=True, capture_output=True)

    package = tmp_path / "spacr"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "measure.py").write_text("a = 1\n")
    git("init", "-q")
    git("add", ".")
    git("commit", "-q", "-m", "one")
    monkeypatch.setattr(spacr, "__file__", str(package / "__init__.py"))
    return tmp_path, git


def _staged(root, git):
    (root / "spacr" / "measure.py").write_text("a = 3\n")
    git("add", "spacr/measure.py")


def _unknown_package(root, _git):
    (root / "spacr" / "extra").mkdir()
    (root / "spacr" / "extra" / "more.py").write_text("")


@pytest.mark.parametrize("change, files, unknown", [
    (lambda root, git: None, [], 0),
    (lambda root, git: (root / ".marker").write_text(""), [], 1),
    (lambda root, git: (root / "spacr" / "notes.txt").write_text(""), [], 1),
    (lambda root, git: (root / "spacr" / "new.py").write_text(""), ["?? spacr/new.py"], 1),
    (_unknown_package, ["?? spacr/extra/more.py"], 1),
    (lambda root, git: (root / "spacr" / "measure.py").write_text("a = 2\n"),
     [" M spacr/measure.py"], 0),
    (_staged, ["M  spacr/measure.py"], 0),
], ids=["clean", "marker", "text-in-package", "module", "package", "edited", "staged"])
def test_only_changed_code_makes_the_checkout_changed(checkout, change, files, unknown):
    from spacr.run_journal import _code_state, _git_hash

    change(*checkout)
    state = _code_state()
    assert state["changed_files"] == files and state["changed_count"] == len(files)
    assert state["unknown_files"] == unknown and state["changed"] is bool(files)
    assert len(state["commit"]) == 40 and state["problem"] is None
    mark = "+dirty" if files else ""
    assert _git_hash(full=True) == state["commit"] + mark
    assert _git_hash() == state["short"] + mark


def test_a_git_that_is_too_slow_is_said(monkeypatch):
    from spacr import run_journal

    def slow(argv, *_args, **_kwargs):
        if "status" in argv:
            raise subprocess.TimeoutExpired(argv, 3)
        return _Result("abc1234\n")

    monkeypatch.setattr(run_journal.subprocess, "run", slow)
    state = run_journal._code_state()
    assert state["commit"] == "abc1234" and state["changed"] is None
    assert "3 seconds" in state["problem"]
    assert run_journal._git_hash() is None


def test_a_record_from_before_is_compared_by_the_rule_it_was_written_with(checkout):
    from spacr.ops_run_infra import _stamp_before_1285, _stamp_matches
    from spacr.run_journal import _git_hash

    root, _git = checkout
    old = {"spacr": "1", "git": _git_hash() + "+dirty"}
    now = {"spacr": "1", "git": _git_hash()}
    assert not _stamp_matches(old, _stamp_before_1285(now))
    (root / ".marker").write_text("")
    now = {"spacr": "1", "git": _git_hash()}
    assert not _stamp_matches(old, now) and _stamp_matches(old, _stamp_before_1285(now))
