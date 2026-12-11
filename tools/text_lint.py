"""Lint spaCR user-facing text against docs/STYLE_USER_TEXT.md.

The rule: user-facing text states what is stored, computed, returned or
required, with names, units and defaults. It does not address the reader,
reassure, promise, ask or exclaim, and it does not describe how a result was
checked.

Surfaces scanned (all read as text or through ``ast``; no spaCR module is
imported):

``settings``  setting tooltips, help and descriptions outside ``spacr/qt``
``api``       docstrings of public modules, classes, functions and methods
``cli``       argparse ``help``, ``description`` and ``epilog`` strings
``qt``        ``tr()`` strings, widget text and tooltips, message boxes
``errors``    literal parts of ``raise X("...")`` messages
``docs``      README.rst, docs/notes/** and docs/source/** (generated pages,
              static assets and translation catalogs excluded; a source note
              under docs/notes/spacr/ only when a published page names it)
``generated`` pages built from the setting help:
              docs/source/_generated/settings_flow.rst and
              Notebooks/reference/*.md, scanned on their own surface so a
              regression in a generator is caught

Code spans, fenced and literal blocks, URLs, identifiers and quoted literal
text are masked before any rule runs. A violation is keyed by file, surface, rule
and a hash of the normalised sentence that holds it, so line moves elsewhere in a
file do not change the key. ``tools/text_lint_baseline.json`` holds the keys
present when the rule was introduced; the count of each key may only fall.

Usage::

    python tools/text_lint.py                     # new and stale versus baseline
    python tools/text_lint.py --all               # every violation
    python tools/text_lint.py --surface docs --json
    python tools/text_lint.py --update-baseline   # drop keys that no longer occur
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASELINE = ROOT / "tools" / "text_lint_baseline.json"
TONE_TEST = ROOT / "tests" / "test_user_facing_tone.py"

SURFACES = ("settings", "api", "cli", "qt", "errors", "docs", "generated")


def _load_idioms():
    """The reviewed metaphor and idiom phrases from tests/test_user_facing_tone.py."""
    spec = importlib.util.spec_from_file_location("_spacr_tone_phrases", TONE_TEST)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return tuple(module.IDIOM_PHRASES)


IDIOM_PHRASES = _load_idioms()

SECOND_PERSON = re.compile(
    r"(?<![\w-])(?:you(?:['’](?:ll|re|ve|d))?|yours?|yourself|yourselves)(?![\w-])",
    re.IGNORECASE)

FIRST_PERSON = re.compile(r"(?<![\w-])(?:we|our|ours|ourselves)(?![\w-])", re.IGNORECASE)

EXCLAMATION = re.compile(r"(?<![!=<\w])!(?![=\[\w])|(?<=\w)!(?=\s|$)")

QUESTION = re.compile(r"\?")

BANNED_LEXICON = {
    "simply": r"simply",
    "just": r"just",
    "easy": r"eas(?:y|ier|iest|ily)",
    "safe": r"(?<!-)safe(?:ly|r|st)?(?!-)",
    "worry": r"worr(?:y|ies|ied)",
    "sorry": r"sorry",
    "great": r"great(?:ly)?",
    "much-comparative": r"much\s+(?:more|less|better|worse|\w+er)",
    "lighter": r"lighter(?!\s+(?:gr[ae]y|shades?|colou?rs?|blue|green|red|tones?|hues?|background))",
    "faster-and-lighter": r"faster\s+and\s+(?:lighter|smaller|leaner)",
    "byte-for-byte": r"byte[\s-]+(?:for|by)[\s-]+byte",
    "checksum": r"checksum(?:s|med|ming)?",
    "behind-the-back": r"behind\s+\w+\s+back",
    "need-a-look": r"needs?\s+a\s+look",
    "dont-worry": r"(?:don['’]t|do\s+not|no\s+need\s+to)\s+worry",
    "lead-in": (r"at\s+a\s+glance|tl;\s*dr|in\s+a\s+nutshell|heads[\s-]+up|good\s+news|"
                r"bad\s+news|bottom\s+line|long\s+story\s+short|rest\s+assured"),
    "marketing": (r"obviously|of\s+course|hopefully|amazing|seamless(?:ly)?|"
                  r"(?<!font\s)awesome|effortless(?:ly)?|painless(?:ly)?|hassle[\s-]free|blazing(?:ly)?|"
                  r"magic(?:al|ally)?|super\s+fast|lightning[\s-]fast"),
}
BANNED_TRIGGERS = {
    "simply": "simpl", "just": "just", "easy": "eas", "safe": "safe", "worry": "worr",
    "sorry": "sorry", "great": "great", "much-comparative": "much", "lighter": "lighter",
    "faster-and-lighter": "faster", "byte-for-byte": "byte", "checksum": "checksum",
    "behind-the-back": "behind", "need-a-look": "look", "dont-worry": "worry",
    "lead-in": "", "marketing": "",
}
BANNED = {name: re.compile(r"(?<![\w-])(?:" + body + r")(?!\w)", re.IGNORECASE)
          for name, body in BANNED_LEXICON.items()}

CHECKSUM_MISMATCH_SURFACES = {"errors", "cli"}
CHECKSUM_MISMATCH = re.compile(
    r"mismatch|(?:does|do|did)\s+not\s+match|differs?\b|failed\s+verification",
    re.IGNORECASE)

IDIOM_TECHNICAL_TERMS = {"shards"}

IDIOM = {phrase: re.compile(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", re.IGNORECASE)
         for phrase in IDIOM_PHRASES if phrase not in IDIOM_TECHNICAL_TERMS}

LEAD_IN_WORDS = re.compile(
    r"^(?:why|what|how|when|where|who|at a glance|things|note|notes|important|heads up|"
    r"tl;dr|in short|summary|bottom line|good news|bad news|also new|warning|tip)\b",
    re.IGNORECASE)

BOLD_OPENER = re.compile(
    r"^\s*(?:[-*+]\s+|\d+[.)]\s+|#+\s+|<li>\s*)?"
    r"(?:\*\*(?P<md>[^*\n]+?)\*\*|<(?P<tag>b|strong)>(?P<html>[^<\n]+?)</(?P=tag)>)"
    r"(?P<rest>.*)$",
    re.IGNORECASE)

RULES = ("second-person", "first-person", "bold-opener", "exclamation", "question",
         "banned-word", "idiom")


@dataclass(frozen=True)
class Unit:
    """One piece of user-facing text found in a file."""

    surface: str
    path: str
    line: int
    text: str
    fmt: str


@dataclass(frozen=True)
class Violation:
    """One rule hit inside one sentence of a unit."""

    surface: str
    path: str
    line: int
    rule: str
    detail: str
    sentence: str

    @property
    def key(self) -> str:
        """Baseline key: file, surface, rule and hash of the normalised sentence."""
        return f"{self.path}|{self.surface}|{self.rule}|{sentence_hash(self.sentence)}"


def normalise(sentence: str) -> str:
    """Lower case, single spaces, no surrounding markup or punctuation runs."""
    return re.sub(r"\s+", " ", sentence).strip().casefold()


def sentence_hash(sentence: str) -> str:
    """Twelve hex digits of the SHA-1 of the normalised sentence."""
    return hashlib.sha1(normalise(sentence).encode("utf-8")).hexdigest()[:12]


def _blank(match: re.Match) -> str:
    return re.sub(r"[^\n]", " ", match.group(0))


_URL = re.compile(r"<?(?:https?|ftp|file)://[^\s<>)\]]+>?|\bwww\.[^\s<>)\]]+|\b[\w.+-]+@[\w-]+\.[\w.-]+")
_INLINE_CODE = re.compile(r"``.+?``|`[^`\n]+`")
_RST_ROLE = re.compile(r":[\w:+-]+:`[^`\n]*`_?")
_RST_LINK = re.compile(r"`([^`<\n]*?)\s*<[^>\n]+>`__?")
_MD_LINK_TARGET = re.compile(r"(?<=\])\([^)\n]*\)")
_HTML_TAG = re.compile(r"</?[A-Za-z][^<>\n]*>|<!--.*?-->|&[a-z]+;|&#\d+;", re.DOTALL)
_DOUBLE_QUOTED = re.compile(r"\"[^\"\n]{0,200}\"|“[^”\n]{0,200}”")
_SINGLE_QUOTED = re.compile(r"(?<![\w'’])'[^'\n]{1,120}'(?!\w)|‘[^’\n]{1,120}’")
_IDENTIFIER = re.compile(
    r"(?<![\w-])(?:"
    r"[\w.]*[A-Za-z0-9]_[\w.]*"
    r"|\w+(?:\.\w+)+"
    r"|[\w.~-]*/[\w./~*-]*"
    r"|--?[a-z][\w-]*"
    r"|[a-z]+[A-Z]\w*"
    r"|[A-Z][a-z]+[A-Z]\w*"
    r"|Q[A-Z]\w+"
    r"|\{[^{}\n]*\}"
    r"|<[\w .-]+>"
    r"|\S*(?:\(\?|\\[dwsDWSbB.]|\[\^)\S*"
    r")(?![\w-])")
_PLACEHOLDER = re.compile(r"%(?:\(\w+\))?[-+ #0]*\d*(?:\.\d+)?[sdifrgexXc%]")


def mask_inline(text: str) -> str:
    """Blank code spans, links, URLs, tags, quoted literals and identifiers.

    The result has the same length and line breaks as ``text`` so offsets
    found in it point into the original.
    """
    for pattern in (_RST_ROLE, _INLINE_CODE, _URL, _MD_LINK_TARGET, _HTML_TAG,
                    _DOUBLE_QUOTED, _SINGLE_QUOTED, _PLACEHOLDER, _IDENTIFIER):
        text = pattern.sub(_blank, text)
    return text


def _mask_rst_link(text: str) -> str:
    def keep_label(match: re.Match) -> str:
        label = match.group(1)
        return label + " " * (len(match.group(0)) - len(label))
    return _RST_LINK.sub(keep_label, text)


_FENCE = re.compile(r"^\s*(```|~~~)")
_CODE_DIRECTIVES = {
    "code", "code-block", "sourcecode", "literalinclude", "highlight", "math",
    "raw", "image", "figure", "toctree", "include", "csv-table", "graphviz",
    "only", "autosummary", "automodule", "autoclass", "autofunction",
    "autodata", "automethod", "autoattribute", "currentmodule", "module",
    "program", "option", "envvar", "parsed-literal", "testcode", "doctest",
    "testoutput", "plot", "video", "youtube", "mermaid", "jupyter-execute",
}
_DIRECTIVE = re.compile(r"^(\s*)\.\.\s+(?:([\w:-]+)::|_[^:]*:|\|[^|]+\|)")


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" \t"))


def mask_blocks(text: str, fmt: str) -> str:
    """Blank fenced code, rst literal blocks, directives, comments and doctests."""
    lines = text.split("\n")
    out = []
    in_fence = None
    literal_indent = None
    pending_literal = None
    for line in lines:
        stripped = line.strip()
        if in_fence is not None:
            out.append(" " * len(line))
            if stripped.startswith(in_fence):
                in_fence = None
            continue
        fence = _FENCE.match(line)
        if fence:
            in_fence = fence.group(1)
            out.append(" " * len(line))
            continue
        if literal_indent is not None:
            if not stripped or _indent(line) > literal_indent:
                out.append(" " * len(line))
                continue
            literal_indent = None
        if pending_literal is not None:
            if not stripped:
                out.append(" " * len(line))
                continue
            if _indent(line) > pending_literal:
                literal_indent = pending_literal
                pending_literal = None
                out.append(" " * len(line))
                continue
            pending_literal = None
        if stripped.startswith(">>>") or stripped.startswith("... ") and fmt == "rst":
            out.append(" " * len(line))
            continue
        if fmt in ("rst", "md"):
            directive = _DIRECTIVE.match(line)
            if directive or (fmt == "rst" and stripped.startswith("..")
                             and not stripped.startswith("...")):
                name = directive.group(2) if directive else None
                if name is None or name.split(":")[-1] in _CODE_DIRECTIVES:
                    literal_indent = _indent(line)
                out.append(" " * len(line))
                continue
            if fmt == "rst" and stripped.endswith("::"):
                pending_literal = _indent(line)
                out.append(line[: len(line.rstrip()) - 1] + " " * (len(line) - len(line.rstrip()) + 1))
                continue
        out.append(line)
    return "\n".join(out)


def _sentence_at(text: str, offset: int) -> tuple[str, int]:
    """The sentence of ``text`` around ``offset`` and its 0-based line index."""
    start = text.rfind("\n", 0, offset) + 1
    end = text.find("\n", offset)
    end = len(text) if end < 0 else end
    line = text[start:end]
    local = offset - start
    left = 0
    for match in re.finditer(r"[.!?:;](?=\s+[A-Z0-9*(`'\"-])", line[:local]):
        left = match.end()
    right_match = re.search(r"[.!?](?=\s|$)", line[local + 1:])
    right = len(line) if right_match is None else local + 1 + right_match.end()
    return line[left:right].strip(), text.count("\n", 0, offset)


def check_unit(unit: Unit) -> list[Violation]:
    """Every rule hit in one unit of text."""
    original = unit.text
    if unit.fmt in ("md", "rst"):
        original = _mask_rst_link(original)
    blocked = mask_blocks(original, unit.fmt)
    masked = mask_inline(blocked)
    hits: list[tuple[str, int, str]] = []
    for match in SECOND_PERSON.finditer(masked):
        hits.append(("second-person", match.start(), match.group(0)))
    for match in FIRST_PERSON.finditer(masked):
        hits.append(("first-person", match.start(), match.group(0)))
    for match in EXCLAMATION.finditer(masked):
        hits.append(("exclamation", match.start(), "!"))
    for match in QUESTION.finditer(masked):
        hits.append(("question", match.start(), "?"))
    lowered = masked.casefold()
    for name, pattern in BANNED.items():
        if BANNED_TRIGGERS[name] in lowered:
            for match in pattern.finditer(masked):
                if name == "checksum" and _reports_mismatch(unit, masked, match.start()):
                    continue
                hits.append(("banned-word", match.start(), match.group(0)))
    for phrase, pattern in IDIOM.items():
        if phrase in lowered:
            for match in pattern.finditer(masked):
                hits.append(("idiom", match.start(), match.group(0)))
    offset = 0
    for line in blocked.split("\n"):
        found = BOLD_OPENER.match(line)
        if found:
            bold = (found.group("md") or found.group("html") or "").strip()
            rest = found.group("rest").strip()
            if _is_bold_opener(bold, rest):
                hits.append(("bold-opener", offset + found.start(), bold))
        offset += len(line) + 1
    violations = []
    for rule, position, detail in hits:
        sentence, line_index = _sentence_at(original, position)
        violations.append(Violation(unit.surface, unit.path, unit.line + line_index,
                                    rule, detail.strip(), sentence or detail))
    return violations


def _reports_mismatch(unit: Unit, masked: str, offset: int) -> bool:
    """True for error or CLI text whose sentence reports a checksum mismatch."""
    if unit.surface not in CHECKSUM_MISMATCH_SURFACES:
        return False
    sentence, _line = _sentence_at(masked, offset)
    return bool(CHECKSUM_MISMATCH.search(sentence))


def _is_bold_opener(bold: str, rest: str) -> bool:
    """True when a line-leading bold run is a headline lead-in, not a term label."""
    if not bold or "`" in bold or "``" in bold:
        return False
    if mask_inline(bold).strip() == "":
        return False
    if LEAD_IN_WORDS.match(bold):
        return True
    if bold[-1] in ".?!":
        return True
    if bold.endswith(":") and len(bold.split()) > 4:
        return True
    if not rest and len(bold.split()) >= 2 and not bold.endswith(":"):
        return True
    return False


def _string_of(node: ast.AST) -> str | None:
    """The literal text of a string-like expression, placeholders as ``{}``."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return "".join(part.value if isinstance(part, ast.Constant) else "{}"
                       for part in node.values)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _string_of(node.left), _string_of(node.right)
        if left is not None or right is not None:
            return (left or "{}") + (right or "{}")
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
        return _string_of(node.left)
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr == "format"):
        return _string_of(node.func.value)
    return None


def _strings_in(node: ast.AST):
    """String literals held by a value: dict values, sequences, conditionals."""
    text = _string_of(node)
    if text is not None:
        yield node, text
        return
    if isinstance(node, ast.Dict):
        for value in node.values:
            if value is not None:
                yield from _strings_in(value)
    elif isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        for element in node.elts:
            yield from _strings_in(element)
    elif isinstance(node, ast.IfExp):
        yield from _strings_in(node.body)
        yield from _strings_in(node.orelse)
    elif isinstance(node, ast.DictComp):
        yield from _strings_in(node.value)


TEXT_NAME = re.compile(r"(?i)(?:tool_?tips?|(?:^|_)tips?(?:_|$)|help|description|hint|blurb)")
ARGPARSE_CALLS = {"add_argument", "add_parser", "ArgumentParser",
                  "add_argument_group", "add_subparsers"}
ARGPARSE_KEYWORDS = {"help", "description", "epilog"}
SETTING_KEYWORDS = {"tooltip", "tool_tip", "tip", "help", "description", "hint"}
QT_KEYWORDS = SETTING_KEYWORDS | {"text", "title", "placeholder", "message", "label",
                                  "status_tip", "whats_this", "intro", "caption"}
TR_CALLS = {"tr", "_tr", "tr_noop", "QT_TR_NOOP", "QT_TRANSLATE_NOOP"}
QT_SETTERS = {"setToolTip", "setText", "setWindowTitle", "setPlaceholderText",
              "setStatusTip", "setWhatsThis", "setTitle", "setLabelText",
              "showMessage", "setInformativeText", "setDetailedText"}
QT_WIDGETS = {"QLabel", "QPushButton", "QCheckBox", "QRadioButton", "QGroupBox",
              "QAction", "QToolButton", "QCommandLinkButton"}
QT_MESSAGE_BOX = {"information", "warning", "critical", "question", "about"}


def _call_name(node: ast.Call) -> str:
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def _target_names(node: ast.AST):
    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
    for target in targets:
        if isinstance(target, ast.Name):
            yield target.id
        elif isinstance(target, ast.Attribute):
            yield target.attr
        elif isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name):
            yield target.value.id


def _is_public_path(rel: str) -> bool:
    parts = Path(rel).with_suffix("").parts
    return all(not part.startswith("_") or part == "__init__" for part in parts)


def _python_excluded(rel: str, source_head: str) -> bool:
    if rel.startswith(("spacr/resources/", "spacr/qt/i18n_catalogs/")):
        return True
    if re.match(r"spacr/qt/i18n_module_summaries_\w+\.py$", rel):
        return True
    if re.search(r"generated\W+do not edit", source_head, re.IGNORECASE):
        return True
    return False


def _api_ignored(rel: str) -> bool:
    return ("/tests/" in rel or rel.startswith("spacr/qt/tutorial/")
            or "/_generators/" in rel)


def python_units(path: Path, surfaces: set[str]) -> list[Unit]:
    """User-facing strings of one spaCR source file."""
    rel = path.relative_to(ROOT).as_posix()
    source = path.read_text(encoding="utf-8", errors="replace")
    if _python_excluded(rel, source[:600]):
        return []
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    in_qt = rel.startswith("spacr/qt/")
    units: list[Unit] = []
    seen: set[int] = set()

    def add(surface: str, node: ast.AST, text: str, fmt: str = "plain") -> None:
        if surface not in surfaces or id(node) in seen or not text.strip():
            return
        seen.add(id(node))
        units.append(Unit(surface, rel, getattr(node, "lineno", 1), text, fmt))

    def add_value(surface: str, value: ast.AST) -> None:
        for node, text in _strings_in(value):
            add(surface, node, text)

    if "api" in surfaces and not _api_ignored(rel) and _is_public_path(rel):
        _collect_docstrings(tree, add)

    text_surface = "qt" if in_qt else "settings"
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            if any(TEXT_NAME.search(name) for name in _target_names(node)):
                add_value(text_surface, node.value)
        elif isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call) and node.exc.args:
            text = _string_of(node.exc.args[0])
            if text is not None:
                add("errors", node.exc.args[0], text)
        elif isinstance(node, ast.Call):
            name = _call_name(node)
            if name in ARGPARSE_CALLS:
                for keyword in node.keywords:
                    if keyword.arg in ARGPARSE_KEYWORDS:
                        add_value("cli", keyword.value)
                continue
            if name in TR_CALLS and node.args:
                text = _string_of(node.args[0])
                if text is not None:
                    add("qt", node.args[0], text)
                continue
            if name == "translate" and len(node.args) >= 2:
                text = _string_of(node.args[1])
                if text is not None:
                    add("qt", node.args[1], text)
                continue
            if name == "update" and isinstance(node.func, ast.Attribute):
                owner = node.func.value
                owner_name = owner.id if isinstance(owner, ast.Name) else (
                    owner.attr if isinstance(owner, ast.Attribute) else "")
                if TEXT_NAME.search(owner_name):
                    for arg in node.args:
                        add_value(text_surface, arg)
                continue
            if name in QT_SETTERS or name in QT_WIDGETS:
                if node.args:
                    text = _string_of(node.args[0])
                    if text is not None:
                        add("qt", node.args[0], text)
            if (name in QT_MESSAGE_BOX and isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "QMessageBox"):
                for arg in node.args[1:3]:
                    text = _string_of(arg)
                    if text is not None:
                        add("qt", arg, text)
            keywords = QT_KEYWORDS if in_qt else SETTING_KEYWORDS
            for keyword in node.keywords:
                if keyword.arg in keywords:
                    add_value(text_surface, keyword.value)
    return units


def _collect_docstrings(tree: ast.Module, add) -> None:
    def visit(node: ast.AST, public: bool) -> None:
        docstring = ast.get_docstring(node, clean=True)
        if docstring and public:
            first = node.body[0]
            add("api", first.value, docstring, "rst")
        if isinstance(node, (ast.Module, ast.ClassDef)):
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    visit(child, public and not child.name.startswith("_"))
    visit(tree, True)


DOC_SUFFIXES = {".md": "md", ".rst": "rst", ".txt": "md"}
DOC_EXCLUDED_PARTS = {"_generated", "_static", "_extra", "_autoapi_templates", "i18n",
                      "locale", "locales", "_build"}


SOURCE_NOTES = "docs/notes/spacr/"
SOURCE_NOTE_PATH = re.compile(r"docs/notes/spacr/[\w./-]+?\.md")
PUBLISHED_TEXT_SUFFIXES = {".rst", ".md", ".txt", ".html", ".py", ".ipynb", ".json"}


def published_source_notes() -> set[str]:
    """Source notes under docs/notes/spacr/ that a published page names.

    The notes there are developer prose lifted out of code comments by
    tools/extract_source_notes.py. The Sphinx site does not build them (no
    toctree, include or literalinclude points into docs/notes). A note is in
    scope when its path appears in README.rst, in docs/source, in Notebooks,
    or in user-facing text of a spaCR module: a public docstring (published
    by the API reference) or a GUI, CLI, setting or error string.
    """
    found: set[str] = set()
    texts = []
    for path in (ROOT / "README.rst", ROOT / "README.md"):
        if path.is_file():
            texts.append(path.read_text(encoding="utf-8", errors="replace"))
    for top in (ROOT / "docs" / "source", ROOT / "Notebooks"):
        if not top.is_dir():
            continue
        for path in top.rglob("*"):
            if path.suffix in PUBLISHED_TEXT_SUFFIXES and path.is_file() \
                    and "_build" not in path.parts:
                texts.append(path.read_text(encoding="utf-8", errors="replace"))
    for text in texts:
        found.update(SOURCE_NOTE_PATH.findall(text))
    for path in python_files():
        source = path.read_text(encoding="utf-8", errors="replace")
        if SOURCE_NOTES not in source:
            continue
        for unit in _published_python_text(path, source):
            found.update(SOURCE_NOTE_PATH.findall(unit))
    return found


def _published_python_text(path: Path, source: str) -> list[str]:
    rel = path.relative_to(ROOT).as_posix()
    texts = [unit.text for unit in python_units(path, set(SURFACES))]
    if not _api_ignored(rel) and _is_public_path(rel):
        try:
            tree = ast.parse(source)
        except SyntaxError:
            return texts
        _collect_docstrings(tree, lambda _s, _n, text, _f="plain": texts.append(text))
    return texts


def doc_files() -> list[Path]:
    """README.rst plus docs/notes/** and docs/source/** prose files.

    Source notes under docs/notes/spacr/ are included only when
    :func:`published_source_notes` finds a published page that names them.
    """
    files = [p for p in (ROOT / "README.rst", ROOT / "README.md") if p.is_file()]
    published = published_source_notes()
    for top in (ROOT / "docs" / "notes", ROOT / "docs" / "source"):
        for path in sorted(top.rglob("*")):
            if path.suffix not in DOC_SUFFIXES or not path.is_file():
                continue
            rel = path.relative_to(ROOT).as_posix()
            parts = set(path.relative_to(ROOT).parts)
            if parts & DOC_EXCLUDED_PARTS or "help_index" in path.name or "help_search" in path.name:
                continue
            if rel.startswith(SOURCE_NOTES) and rel not in published:
                continue
            files.append(path)
    return files


GENERATED_FILES = ("docs/source/_generated/settings_flow.rst",)
GENERATED_GLOBS = ("Notebooks/reference/*.md",)


def generated_files() -> list[Path]:
    """User-facing pages generated from the setting help."""
    files = [ROOT / rel for rel in GENERATED_FILES if (ROOT / rel).is_file()]
    for pattern in GENERATED_GLOBS:
        files.extend(sorted(ROOT.glob(pattern)))
    return files


def doc_units(path: Path, surface: str = "docs") -> list[Unit]:
    """One unit per prose document."""
    rel = path.relative_to(ROOT).as_posix()
    text = path.read_text(encoding="utf-8", errors="replace")
    return [Unit(surface, rel, 1, text, DOC_SUFFIXES.get(path.suffix, "md"))]


def python_files() -> list[Path]:
    """Every spaCR source file."""
    return sorted(p for p in (ROOT / "spacr").rglob("*.py") if "__pycache__" not in p.parts)


def collect(surfaces: set[str], extra: list[Path] | None = None) -> list[Violation]:
    """Every violation on the chosen surfaces."""
    units: list[Unit] = []
    if surfaces - {"docs", "generated"}:
        for path in python_files():
            units.extend(python_units(path, surfaces))
    if "docs" in surfaces:
        for path in doc_files():
            units.extend(doc_units(path))
    if "generated" in surfaces:
        for path in generated_files():
            units.extend(doc_units(path, "generated"))
    for path in extra or ():
        path = path.resolve()
        rel = path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)
        fmt = DOC_SUFFIXES.get(path.suffix, "md")
        units.append(Unit("extra", rel, 1, path.read_text(encoding="utf-8"), fmt))
    violations: list[Violation] = []
    for unit in units:
        violations.extend(check_unit(unit))
    return violations


def counts(violations: list[Violation]) -> Counter:
    """Occurrences per baseline key."""
    return Counter(v.key for v in violations)


def load_baseline(path: Path) -> dict:
    """The baseline document, or an empty one."""
    if not path.is_file():
        return {"violations": {}}
    return json.loads(path.read_text(encoding="utf-8"))


def write_baseline(path: Path, violations: list[Violation], keep: Counter | None = None) -> None:
    """Write the baseline; ``keep`` limits each key to at most that count."""
    current = counts(violations)
    entries = {}
    for key in sorted(current):
        count = current[key] if keep is None else min(current[key], keep.get(key, 0))
        if count > 0:
            entries[key] = count
    by_surface: Counter = Counter()
    by_rule: Counter = Counter()
    for key, count in entries.items():
        _path, surface, rule, _digest = key.split("|")
        by_surface[surface] += count
        by_rule[rule] += count
    document = {
        "about": ("Violations of docs/STYLE_USER_TEXT.md present when tools/text_lint.py "
                  "was introduced. Keys are file|surface|rule|sentence-hash; values are "
                  "occurrence counts. Counts may only fall: after removing a violation run "
                  "python tools/text_lint.py --update-baseline."),
        "total": sum(entries.values()),
        "by_surface": dict(sorted(by_surface.items())),
        "by_rule": dict(sorted(by_rule.items())),
        "violations": entries,
    }
    text = json.dumps({k: v for k, v in document.items() if k != "violations"},
                      indent=1, sort_keys=True, ensure_ascii=False)
    lines = [f" {json.dumps(key)}: {count}" for key, count in entries.items()]
    text = text[:-2] + ',\n "violations": {\n' + ",\n".join(" " + line for line in lines) + "\n }\n}\n"
    path.write_text(text, encoding="utf-8")


def compare(violations: list[Violation], baseline: dict,
            surfaces: set[str] | None = None) -> tuple[list[Violation], dict]:
    """Violations beyond the baseline, and baseline keys whose count fell."""
    allowed = {key: count for key, count in baseline.get("violations", {}).items()
               if surfaces is None or key.split("|")[1] in surfaces}
    current = counts(violations)
    used: Counter = Counter()
    new = []
    for violation in violations:
        used[violation.key] += 1
        if used[violation.key] > allowed.get(violation.key, 0):
            new.append(violation)
    stale = {key: (allowed[key], current.get(key, 0)) for key in allowed
             if current.get(key, 0) < allowed[key]}
    return new, stale


def _excerpt(text: str, width: int = 120) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) <= width else text[: width - 3] + "..."


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        description="Check spaCR user-facing text against docs/STYLE_USER_TEXT.md.")
    parser.add_argument("--surface", action="append", choices=SURFACES,
                        help="Surface to scan; repeatable. Default: all surfaces.")
    parser.add_argument("--json", action="store_true",
                        help="Print violations as a JSON list.")
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE,
                        help="Baseline file. Default: tools/text_lint_baseline.json.")
    parser.add_argument("--all", action="store_true",
                        help="Report every violation, including those in the baseline.")
    parser.add_argument("--update-baseline", action="store_true",
                        help="Remove baseline entries that no longer occur. Never adds entries.")
    parser.add_argument("--rebuild-baseline", action="store_true",
                        help="Write the baseline from the current tree, adding entries. "
                             "Maintainer decision only.")
    parser.add_argument("--path", type=Path, action="append", default=[],
                        help="Extra Markdown or rst file to check in addition to the surfaces.")
    parser.add_argument("--summary", action="store_true",
                        help="Print counts per surface and per rule.")
    args = parser.parse_args(argv)

    surfaces = set(args.surface or SURFACES)
    violations = collect(surfaces, args.path)
    if args.rebuild_baseline:
        write_baseline(args.baseline, violations)
        print(f"{args.baseline}: {len(violations)} violations recorded")
        return 0
    baseline = load_baseline(args.baseline)
    if args.update_baseline:
        if args.surface:
            parser.error("--update-baseline scans every surface; omit --surface")
        keep = Counter(baseline.get("violations", {}))
        new, _stale = compare(violations, baseline)
        write_baseline(args.baseline, violations, keep=keep)
        print(f"{args.baseline}: {sum(min(c, keep.get(k, 0)) for k, c in counts(violations).items())}"
              f" violations kept; {len(new)} new violations are not added")
        for violation in new:
            print(_format(violation))
        return 1 if new else 0
    if args.summary:
        _print_summary(violations)
        return 0
    if args.all:
        report, stale = violations, {}
    else:
        report, stale = compare(violations, baseline, None if not args.surface else surfaces)
    if args.json:
        print(json.dumps([{"path": v.path, "line": v.line, "surface": v.surface,
                           "rule": v.rule, "detail": v.detail, "sentence": v.sentence,
                           "key": v.key} for v in report], indent=1, ensure_ascii=False))
    else:
        for violation in report:
            print(_format(violation))
        for key, (expected, found) in sorted(stale.items()):
            print(f"{key.split('|')[0]}: stale-baseline {key} recorded {expected}, found {found}")
        print(f"{len(report)} violations reported, {len(stale)} stale baseline entries, "
              f"{len(violations)} in total", file=sys.stderr)
    return 1 if report or stale else 0


def _format(violation: Violation) -> str:
    return (f"{violation.path}:{violation.line} {violation.rule} "
            f"[{violation.detail}] {_excerpt(violation.sentence)}")


def _print_summary(violations: list[Violation]) -> None:
    by_surface = Counter(v.surface for v in violations)
    by_rule = Counter(v.rule for v in violations)
    by_file = Counter(v.path for v in violations)
    print("surface", dict(sorted(by_surface.items())))
    print("rule", dict(sorted(by_rule.items())))
    for path, count in by_file.most_common(15):
        print(f"{count:6d} {path}")


if __name__ == "__main__":
    sys.exit(main())
