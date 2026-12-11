"""The user-facing text rule (docs/STYLE_USER_TEXT.md) and its ratchet.

tools/text_lint.py scans every user-facing surface. The ratchet compares the
scan with tools/text_lint_baseline.json: a violation outside the baseline
fails (new text must follow the rule), and a baseline entry that no longer
occurs fails too (the entry must be deleted with ``--update-baseline``, so
the baseline only shrinks).
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "text_lint.py"


def _load():
    spec = importlib.util.spec_from_file_location("_spacr_text_lint", TOOL)
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("_spacr_text_lint", module)
    spec.loader.exec_module(module)
    return module


lint = _load()


def _rules(text: str, fmt: str = "plain", surface: str = "qt") -> list[str]:
    unit = lint.Unit(surface, "example.py", 1, text, fmt)
    return sorted(v.rule for v in lint.check_unit(unit))


@pytest.fixture(scope="module")
def scan():
    return lint.collect(set(lint.SURFACES))


def test_no_violation_outside_the_baseline(scan):
    baseline = lint.load_baseline(lint.DEFAULT_BASELINE)
    new, _stale = lint.compare(scan, baseline)
    listing = "\n".join(lint._format(v) for v in new[:40])
    assert not new, (
        f"{len(new)} user-facing text violations not in tools/text_lint_baseline.json. "
        f"Rewrite the text to follow docs/STYLE_USER_TEXT.md:\n{listing}")


def test_every_baseline_entry_still_occurs(scan):
    baseline = lint.load_baseline(lint.DEFAULT_BASELINE)
    _new, stale = lint.compare(scan, baseline)
    listing = "\n".join(f"{key}: recorded {old}, found {now}"
                        for key, (old, now) in sorted(stale.items())[:40])
    assert not stale, (
        f"{len(stale)} baseline entries no longer occur. Run "
        f"python tools/text_lint.py --update-baseline and commit the smaller "
        f"baseline:\n{listing}")


def test_baseline_totals_match_its_entries():
    document = json.loads(lint.DEFAULT_BASELINE.read_text(encoding="utf-8"))
    entries = document["violations"]
    assert document["total"] == sum(entries.values())
    by_surface = Counter()
    for key, count in entries.items():
        path, surface, rule, digest = key.split("|")
        assert surface in lint.SURFACES and rule in lint.RULES
        assert len(digest) == 12 and ":" not in path
        by_surface[surface] += count
    assert dict(by_surface) == {k: v for k, v in document["by_surface"].items() if v}


@pytest.mark.parametrize("text", [
    "Do you want to continue",
    "Your originals are kept.",
    "You'll see the table.",
    "Check it yourself.",
])
def test_second_person_is_reported(text):
    assert "second-person" in _rules(text)


@pytest.mark.parametrize("text", [
    "The table is written to the project folder.",
    "The `you` column holds the respondent.",
    "Set 'your_key' to the account name.",
    "Read from https://example.org/your/data.",
])
def test_second_person_skips_code_quotes_identifiers_and_urls(text):
    assert "second-person" not in _rules(text)


def test_first_person_is_reported():
    assert _rules("We write the table to disk.") == ["first-person"]


@pytest.mark.parametrize("line", [
    "- **Why 1.6.0.0.** The storage format changed.",
    "**At a glance**",
    "* **Things to do.** Re-run the plate.",
    "**Is the run complete?** It is.",
    "**Faster and lighter.** Measure runs in a quarter of the time.",
    "<b>Why this matters.</b> The table changed.",
])
def test_bold_lead_ins_are_reported(line):
    assert "bold-opener" in _rules(line, "md", "docs")


@pytest.mark.parametrize("line", [
    "- **Measure**: writes one row per object.",
    "**Default**: 0.5",
    "- **`ops_pixel_read_gate`** requires matching reads.",
    "Original images are moved to orig/ after each field is written.",
])
def test_definition_labels_and_plain_lines_are_not_bold_openers(line):
    assert "bold-opener" not in _rules(line, "md", "docs")


def test_exclamation_is_reported_outside_code():
    assert _rules("The run finished!") == ["exclamation"]
    assert _rules("Rows where `a != b` are dropped.") == []
    assert _rules("![figure](fig.png) shows the plate.", "md", "docs") == []


def test_question_is_reported_outside_code_and_quotes():
    assert _rules("Is the drive mounted?") == ["question"]
    assert _rules("The pattern `(?P<well>\\w+)` names the well.") == []
    assert _rules('The button "Overwrite?" replaces the file.') == []
    assert _rules("Files match (?P<plate>.*)_(?P<well>.*) by default.") == []


@pytest.mark.parametrize("text, word", [
    ("Simply press Run.", "simply"),
    ("It just works.", "just"),
    ("This is easy to set.", "easy"),
    ("The originals are safe.", "safe"),
    ("Do not worry about the folder.", "worry"),
    ("Sorry, the file is missing.", "sorry"),
    ("A great improvement.", "great"),
    ("Measure is much faster.", "much faster"),
    ("Faster and lighter.", "lighter"),
    ("The copy is identical byte for byte.", "byte for byte"),
    ("Every plane is checked against its checksum.", "checksum"),
    ("Nothing is converted behind the back of the user.", "behind the back"),
    ("Old scripts need a look.", "need a look"),
])
def test_banned_lexicon_is_reported(text, word):
    found = [v for v in lint.check_unit(lint.Unit("docs", "x.md", 1, text, "md"))
             if v.rule == "banned-word"]
    assert found and word.split()[0] in found[0].detail.casefold(), text


@pytest.mark.parametrize("text", [
    "The function is thread-safe.",
    "Values greater than 0.5 are kept.",
    "Adjust the threshold to 0.3.",
    "The lighter grey marks controls.",
    "How much memory the run uses is logged.",
    "The `safe_mode` flag is off by default.",
])
def test_banned_lexicon_respects_word_boundaries(text):
    assert "banned-word" not in _rules(text, "md", "docs")


@pytest.mark.parametrize("surface", ["errors", "cli"])
@pytest.mark.parametrize("text", [
    "checksum mismatch: {}",
    "Model file {} does not match the catalogue checksum for {}.",
    "The download of {} does not match its published checksum (SHA-256 {}, expected {}).",
    "{}: the stored checksum differs from the file.",
])
def test_checksum_is_allowed_in_error_and_cli_text_that_reports_a_mismatch(surface, text):
    assert _rules(text, surface=surface) == []


@pytest.mark.parametrize("surface", ["errors", "cli"])
@pytest.mark.parametrize("text", [
    "Both releases require published checksums.",
    "No checksum recorded for {}.",
    "Every plane is checked against its recorded checksum.",
])
def test_checksum_without_a_mismatch_is_reported_in_error_and_cli_text(surface, text):
    assert _rules(text, surface=surface) == ["banned-word"]


@pytest.mark.parametrize("surface, fmt", [
    ("settings", "plain"), ("qt", "plain"), ("api", "rst"),
    ("docs", "md"), ("generated", "rst"),
])
def test_checksum_is_reported_outside_error_and_cli_text_even_with_a_mismatch(surface, fmt):
    assert _rules("checksum mismatch: the file is rewritten.", fmt, surface) == ["banned-word"]
    assert _rules("Its checksum is recorded with the results.", fmt, surface) == ["banned-word"]


def test_idioms_come_from_the_reviewed_tone_list():
    spec = importlib.util.spec_from_file_location("_tone", ROOT / "tests" / "test_user_facing_tone.py")
    tone = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tone)
    assert lint.IDIOM_PHRASES == tone.IDIOM_PHRASES
    assert set(tone.FIGURATIVE_SETTING_PHRASES) <= set(lint.IDIOM_PHRASES)
    assert _rules("A crop setting goes stale silently.") == ["idiom"]
    assert _rules("Masks come back from the worker.") == ["idiom"]


def test_fenced_and_literal_blocks_are_skipped():
    markdown = "Intro line.\n\n```python\nprint('you!')  # why?\n```\n\nThe table is written.\n"
    assert _rules(markdown, "md", "docs") == []
    rst = ("Example::\n\n    you can run this?\n\n.. code-block:: bash\n\n"
           "    echo just do it!\n\nThe table is written.\n")
    assert _rules(rst, "rst", "docs") == []
    doctest = "Return the mean.\n\n>>> you = 1\n>>> you?\n"
    assert _rules(doctest, "rst", "api") == []


def test_reported_line_numbers_point_at_the_violation():
    text = "Line one.\n\n```\ncode\n```\nYou press Run.\n"
    violations = lint.check_unit(lint.Unit("docs", "x.md", 1, text, "md"))
    assert [(v.rule, v.line) for v in violations] == [("second-person", 6)]


def test_keys_ignore_line_numbers_and_other_sentences():
    before = lint.check_unit(lint.Unit("docs", "x.md", 1, "A.\n\nYou press Run.\n", "md"))
    after = lint.check_unit(lint.Unit("docs", "x.md", 1, "A.\nB.\nC.\n\nYou  press Run.\n", "md"))
    assert [v.key for v in before] == [v.key for v in after]
    assert before[0].line != after[0].line
    tooltip = "(int) - Rows kept. Default 5. You can raise it."
    edited = "(int) - Rows kept per well. Default 5. You can raise it."
    first = lint.check_unit(lint.Unit("settings", "s.py", 1, tooltip, "plain"))
    second = lint.check_unit(lint.Unit("settings", "s.py", 1, edited, "plain"))
    assert [v.key for v in first] == [v.key for v in second]


def test_compare_reports_new_and_stale_counts():
    violation = lint.Violation("docs", "x.md", 3, "second-person", "you", "You press Run.")
    baseline = {"violations": {violation.key: 1, "gone.md|docs|question|000000000000": 2}}
    new, stale = lint.compare([violation, violation], baseline)
    assert new == [violation]
    assert stale == {"gone.md|docs|question|000000000000": (2, 0)}


def test_update_never_adds_entries(tmp_path):
    kept = lint.Violation("docs", "x.md", 1, "question", "?", "Is it done?")
    extra = lint.Violation("docs", "y.md", 1, "question", "?", "Why?")
    target = tmp_path / "baseline.json"
    lint.write_baseline(target, [kept, kept, extra], keep=Counter({kept.key: 1}))
    document = json.loads(target.read_text(encoding="utf-8"))
    assert document["violations"] == {kept.key: 1}
    assert document["total"] == 1


def test_python_surfaces_are_extracted(tmp_path, monkeypatch):
    source = '''"""Module docstring for you."""
import argparse
tooltips = {"a": "(int) - You set this. Default 1."}
tooltips.update({"b": "Just a value."})
def public():
    """Return the value you asked for."""
def _private():
    """You never see this."""
def run(parser, label, widget):
    parser.add_argument("--x", help="the thing you want")
    widget.setToolTip(tr("Are you sure?"))
    raise ValueError(f"{label} is not what you passed")
'''
    root = tmp_path
    (root / "spacr").mkdir()
    module = root / "spacr" / "example_mod.py"
    module.write_text(source, encoding="utf-8")
    monkeypatch.setattr(lint, "ROOT", root)
    units = lint.python_units(module, set(lint.SURFACES))
    surfaces = Counter(u.surface for u in units)
    assert surfaces == Counter({"api": 2, "settings": 2, "cli": 1, "qt": 1, "errors": 1})
    assert not any("never see" in u.text for u in units)
    rules = Counter((v.surface, v.rule) for u in units for v in lint.check_unit(u))
    assert rules[("api", "second-person")] == 2
    assert rules[("settings", "second-person")] == 1
    assert rules[("settings", "banned-word")] == 1
    assert rules[("qt", "question")] == 1
    assert rules[("errors", "second-person")] == 1


def test_documentation_scope_includes_release_notes_and_excludes_generated_pages():
    files = {p.relative_to(ROOT).as_posix() for p in lint.doc_files()}
    assert "docs/notes/release_notes_1.6.0.0.md" in files
    assert "README.rst" in files
    assert not any("/_generated/" in f or "/_static/" in f or "/i18n/" in f for f in files)


def test_only_published_source_notes_are_in_scope():
    published = lint.published_source_notes()
    assert "docs/notes/spacr/qt/night_themes.md" in published
    assert "docs/notes/spacr/plaque.md" not in published
    files = {p.relative_to(ROOT).as_posix() for p in lint.doc_files()}
    notes = {f for f in files if f.startswith(lint.SOURCE_NOTES)}
    assert notes == published & notes
    assert notes and all((ROOT / f).is_file() for f in notes)
    assert "docs/notes/spacr/measure.md" not in files


def test_a_source_note_named_by_a_published_page_enters_scope(tmp_path, monkeypatch):
    (tmp_path / "spacr").mkdir()
    (tmp_path / "spacr" / "mod.py").write_text(
        '"""See ``docs/notes/spacr/mod.md``."""\n'
        'def _hidden():\n    """See ``docs/notes/spacr/hidden.md``."""\n', encoding="utf-8")
    (tmp_path / "docs" / "source").mkdir(parents=True)
    (tmp_path / "docs" / "source" / "page.rst").write_text(
        "Notes: https://example.org/blob/main/docs/notes/spacr/page.md\n", encoding="utf-8")
    monkeypatch.setattr(lint, "ROOT", tmp_path)
    assert lint.published_source_notes() == {"docs/notes/spacr/mod.md",
                                              "docs/notes/spacr/page.md"}


def test_generated_pages_are_their_own_surface():
    files = {p.relative_to(ROOT).as_posix() for p in lint.generated_files()}
    assert "docs/source/_generated/settings_flow.rst" in files
    assert any(f.startswith("Notebooks/reference/") and f.endswith(".md") for f in files)
    units = lint.doc_units(ROOT / "docs/source/_generated/settings_flow.rst", "generated")
    assert units[0].surface == "generated"
    text = "The value you set is kept."
    keys = {v.key for surface in ("settings", "generated")
            for v in lint.check_unit(lint.Unit(surface, "x.rst", 1, text, "rst"))}
    assert len(keys) == 2


def test_translation_catalogs_and_generated_modules_are_excluded():
    rels = {p.relative_to(ROOT).as_posix() for p in lint.python_files()}
    assert "spacr/qt/i18n_catalogs/de.py" in rels
    assert lint.python_units(ROOT / "spacr/qt/i18n_catalogs/de.py", set(lint.SURFACES)) == []
    assert lint.python_units(ROOT / "spacr/qt/help_api_index.py", set(lint.SURFACES)) == []


def test_the_style_guide_and_the_agents_rule_follow_the_rule():
    for rel in ("docs/STYLE_USER_TEXT.md", "spacr/resources/AI/AGENTS.md"):
        text = (ROOT / rel).read_text(encoding="utf-8")
        violations = lint.check_unit(lint.Unit("docs", rel, 1, text, "md"))
        assert not violations, [lint._format(v) for v in violations]
    style = (ROOT / "docs/STYLE_USER_TEXT.md").read_text(encoding="utf-8")
    assert style.count("   - Bad:") + style.count("    - Bad:") >= 15
    assert style.count("- Good:") >= 15
    agents = (ROOT / "spacr/resources/AI/AGENTS.md").read_text(encoding="utf-8")
    head = agents[: agents.index("\n1. ")]
    assert "docs/STYLE_USER_TEXT.md" in head and "python tools/text_lint.py" in head


def test_the_linter_does_not_import_spacr():
    code = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('tl', {str(TOOL)!r})\n"
        "m = importlib.util.module_from_spec(spec); sys.modules['tl'] = m\n"
        "spec.loader.exec_module(m)\n"
        "m.collect({'cli'})\n"
        "print(sorted(k for k in sys.modules if k == 'spacr' or k.startswith('spacr.')))\n")
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                            cwd=str(ROOT / "tools"), check=True)
    assert result.stdout.strip() == "[]"
