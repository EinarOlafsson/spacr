"""Every release publishes its hand-written summary of changes (2026-11-05)."""
from pathlib import Path

import yaml

from tools import require_release_notes as notes

ROOT = Path(__file__).resolve().parents[1]


def test_the_published_releases_have_notes_that_pass():
    for version in ("1.5.1.5", "1.5.1.6", "1.6.0.0", "1.6.0.1", "1.6.0.2", "1.6.0.3", "1.6.0.4", "1.6.0.5", "1.6.0.6", "1.6.0.7"):
        assert notes.problems(version) == []


def _notes(version, changes="- Bug in `X` raising `ValueError` when Y.\n" * 30):
    """A release text in the form of the notes, with ``changes`` as its bug list."""
    return (f"# spaCR {version} Release Notes\n\nReleased on 2027-01-15.\n\n"
            f"spaCR {version} is a patch release.\n\n"
            "This release supports Python versions 3.11-3.15.\n\n"
            f"## Bug fixes\n\n{changes}\n## Installation\n\n"
            f'    python -m pip install --upgrade "spacr=={version}"\n')


def test_missing_or_short_notes_are_refused(tmp_path):
    notes_dir = tmp_path / "docs" / "notes"
    notes_dir.mkdir(parents=True)
    assert "does not exist" in notes.problems("9.9.9", notes_dir)[0]
    path = notes.notes_path("9.9.9", notes_dir)
    path.write_text(_notes("9.9.9", "- Small.\n"))
    assert ["characters" in problem for problem in notes.problems("9.9.9", notes_dir)] == [True]
    path.write_text(_notes("9.9.9"))
    assert notes.problems("9.9.9", notes_dir) == []
    assert notes.main(["9.9.8"]) == 1
    path.write_text(_notes("9.9.9") + "x" * 125_000)
    assert any("at most 125000" in problem for problem in notes.problems("9.9.9", notes_dir))


def test_notes_that_leave_the_form_are_refused(tmp_path):
    """Each departure from the form of NumPy's and pandas' notes is named."""
    notes_dir = tmp_path / "docs" / "notes"
    notes_dir.mkdir(parents=True)
    good = _notes("9.9.9")
    for old, new, words in (
            ("# spaCR 9.9.9 Release Notes", "# spaCR 9.9.9", "first line"),
            ("Released on 2027-01-15.", "15 January", "Released on"),
            ("3.11-3.15.", "3.11 and newer.", "supports Python versions"),
            ("## Bug fixes", "## Fixed\n\n- A.\n\n## Bug fixes", "unknown sections"),
            ("## Bug fixes", "## Highlights", "none of"),
            ("## Bug fixes", "## Known issues\n\n- A.\n\n## Bug fixes", "order"),
            ("spacr==9.9.9", "spacr==9.9.8", "does not name"),
            ("- Bug in", "- Fixed a problem where", "earlier notes")):
        assert old in good
        notes.notes_path("9.9.9", notes_dir).write_text(good.replace(old, new, 1))
        found = notes.problems("9.9.9", notes_dir)
        assert len(found) == 1 and words in found[0], (new, found)


def test_the_notes_of_this_version_fit_a_github_release_and_link_the_full_text():
    """GitHub refuses a release text over 125,000 characters, after PyPI has published."""
    assert notes.problems("1.6.0.7") == []
    text = notes.notes_path("1.6.0.7").read_text(encoding="utf-8")
    name = "docs/notes/release_notes_1.6.0.7_full.md"
    assert f"/blob/v1.6.0.7/{name}" in text and (ROOT / name).is_file()


def test_the_release_workflow_checks_and_publishes_the_notes_file():
    jobs = yaml.safe_load((ROOT / ".github/workflows/release.yml").read_text())["jobs"]
    validate = next(step for step in jobs["bump"]["steps"]
                    if step.get("name") == "Validate release version")
    assert 'python tools/require_release_notes.py "$version"' in validate["run"]
    publish = next(step for step in jobs["github-release"]["steps"]
                   if step.get("name") == "Publish release notes and downloadable installers")
    assert "--generate-notes" not in publish["run"]
    assert '--notes-file "$notes"' in publish["run"]
