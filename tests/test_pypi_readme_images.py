"""The PyPI page is the GitHub README with whole sections left out, and nothing else changed."""
import re
import runpy
from html import unescape
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RAW = "https://raw.githubusercontent.com/EinarOlafsson/spacr/main/"
BLOB = "https://github.com/EinarOlafsson/spacr/blob/main/"
#: Sections a reader of the package page looks for, in the README's order.
KEPT = ["spacr", "try-spacr", "hardware-support", "install-spacr", "desktop-application", "pypi-installation",
        "conda-forge-installation", "command-line-entry-points", "core-workflow", "spacr-modules", "other-resources",
        "data", "tutorials", "citing-spacr", "acknowledgments"]


@pytest.fixture(scope="module")
def setup():
    import setuptools

    original = setuptools.setup
    setuptools.setup = lambda **kwargs: None
    try:
        return runpy.run_path(str(ROOT / "setup.py"))
    finally:
        setuptools.setup = original


@pytest.fixture(scope="module")
def source():
    return (ROOT / "README.rst").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def page(setup):
    return setup["long_description_for"](ROOT)


def _panels(text, suffix):
    return re.findall(r'docs/readme_images/en/([^"]+?)' + re.escape(suffix) + '"', text)


def _is_left_out(setup, name):
    return any(re.fullmatch(re.escape(section) + r"[-\d]*(?:link[-\d]*)?", name) for section in setup["PYPI_LEAVES_OUT"])


def test_the_page_has_every_panel_of_the_readme_but_the_sections_left_out(setup, source, page):
    expected = [name for name in re.findall(r'src="docs/readme_images/en/([^"]+)\.svg"', source)
                if not _is_left_out(setup, name)]
    assert _panels(page, ".desktop.svg") == expected
    assert [name for name in _panels(page, ".svg") if not name.endswith(".desktop")] == expected
    assert [name for name in expected if name in KEPT] == KEPT


def test_every_name_left_out_is_a_section_of_the_readme(setup, source):
    panels = set(re.findall(r'src="docs/readme_images/en/([^"]+)\.svg"', source))
    missing = [section for section in setup["PYPI_LEAVES_OUT"]
               if not any(re.fullmatch(re.escape(section) + r"[-\d]*", name) for name in panels)]
    assert missing == []


def test_badges_buttons_and_commands_are_those_of_the_readme(setup, source, page):
    badges = re.search(r"(?m)^(\|Website\|.*)$", source)[1].count("|") // 2
    assert page.split("\n", 1)[0].count("<img") == badges
    for folder in ("workflow", "platforms", "databanks"):
        pictures = set(re.findall(rf"docs/readme_assets/cells/{folder}/[\w.-]+", source))
        assert pictures and pictures == set(re.findall(rf"docs/readme_assets/cells/{folder}/[\w.-]+", page))
    commands = [re.sub(r"(?m)^   ", "", code).strip("\n")
                for code in re.findall(r"(?m)^\.\. code-block:: bash\n\n((?:   .*\n|\n(?=   ))+)", source)]
    shown = re.findall(r"```bash\n(.*?)\n```", page, re.S)
    assert len(shown) >= 7 and [code for code in shown if code not in commands] == []


def test_the_page_stays_below_its_limit(setup, page):
    assert 20_000 < len(page) <= setup["PYPI_CHARACTERS"] - 200, "room for the note of the release commit"


def test_links_are_absolute_and_name_files_of_the_repository(page):
    for value in re.findall(r'(?:src|href)="([^"]*)"', page):
        assert value.startswith("https://") or value.startswith("mailto:"), value
    named = re.findall("(?:" + re.escape(RAW) + "|" + re.escape(BLOB) + r')([^\s">#]+)', page)
    assert len(named) > 100
    assert sorted({path for path in named if not (ROOT / unescape(path)).is_file()}) == []


def test_a_block_without_a_form_stops_the_build(setup, source):
    with pytest.raises(ValueError, match="no form"):
        setup["pypi_page"](source + "\n\nA paragraph of plain text.\n", ROOT)


def test_a_tree_without_drawings_uses_the_finished_page_or_one_sentence(setup, tmp_path):
    (tmp_path / "README.rst").write_text("x", encoding="utf-8")
    assert setup["long_description_for"](tmp_path).startswith("spaCR: spatial phenotype analysis")
    (tmp_path / "README_PYPI.md").write_text("the page", encoding="utf-8")
    assert setup["long_description_for"](tmp_path) == "the page"
