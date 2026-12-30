"""The README on GitHub and the page on PyPI keep the layout the maintainer approved on 30 December 2026.

1.6.0.1 to 1.6.0.4 showed raw text on PyPI and 1.6.0.5 a different page; no
test noticed, because each looked at the text and not at the page a reader
sees. The approved layout is tests/data/public_pages/layout.json. A wanted
change of a page is recorded with ``tools/check_public_pages.py approve``.
"""
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def pages():
    spec = importlib.util.spec_from_file_location("check_public_pages", ROOT / "tools/check_public_pages.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def approved(pages):
    return json.loads(pages.APPROVED.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def readme():
    return (ROOT / "README.rst").read_text(encoding="utf-8")


def test_both_pages_of_this_tree_have_the_approved_layout(pages, approved):
    assert pages.check_local(approved) == []


def test_the_pypi_page_is_the_github_page_without_whole_sections(approved):
    github, pypi = approved["github"], approved["pypi"]
    assert [name for name in github["sections"] if name in pypi["sections"]] == pypi["sections"]
    assert pypi["badges"] == github["badges"] and pypi["buttons"] == github["buttons"] and pypi["cover"] and github["cover"]


def test_a_lost_an_added_and_a_moved_section_are_found(pages, approved, readme):
    lost = "\n".join(line for line in readme.split("\n") if "/hardware-support" not in line)
    assert "missing ['hardware-support']" in pages.compare("github", pages.layout(lost), approved)[0]
    added = readme + '\n.. raw:: html\n\n   <div><img src="docs/readme_images/en/new-section.svg" alt="x"></div>\n'
    assert "added ['new-section']" in pages.compare("github", pages.layout(added), approved)[0]
    found = pages.layout(readme)
    found["sections"] = found["sections"][1:] + found["sections"][:1]
    assert "order changed" in pages.compare("github", found, approved)[0]


def test_a_lost_badge_button_and_cover_are_found(pages, approved, readme):
    problems = pages.compare("github", pages.layout(
        readme.replace("https://img.shields.io/badge/Tutorials-4A9EFF", "x").replace("workflow/mask.png", "x")
        .replace("docs/readme_assets/cover", "x")), approved)
    assert len(problems) == 3 and "17 badges" in problems[0] and "cover" in problems[1] and "'mask'" in problems[2]


def test_the_page_of_1_6_0_5_is_not_the_approved_page(pages, approved):
    """That page had headings, slides and a table of modules of its own."""
    page = ("[![PyPI](https://img.shields.io/pypi/v/spacr)](https://pypi.org/project/spacr/)\n\n# spaCR\n\n## Install\n\n"
            '| <img src="https://raw.githubusercontent.com/EinarOlafsson/spacr/main/spacr/resources/icons/workflow/mask.png" width="48"> | Mask |\n')
    assert any("sections differ" in line for line in pages.compare("pypi", pages.layout(page), approved))


@pytest.mark.parametrize("html", [
    "<pre>.. |PyPI| image:: https://img.shields.io/pypi/v/spacr\n   :target: https://pypi.org</pre>",
    "<p>.. raw:: html</p>", "<p>|Website| |Docs|</p>", "<p>&lt;div class=x&gt;</p>", "<p>```bash</p>", "<p>[text](https://x)</p>"])
def test_markup_shown_as_text_is_found(pages, html):
    if html.startswith("<pre>"):  # PyPI shows a page it does not render in one <pre>, which holds no section either
        assert pages.layout(html)["sections"] == []
    else:
        assert pages.shown_as_text(html)


def test_code_blocks_and_words_are_not_taken_for_markup(pages):
    assert pages.shown_as_text("<p>spaCR reads a|b and 1 < 2.</p><pre>.. image:: x | y |</pre><code>|x|</code>") == []


@pytest.mark.network
def test_github_renders_this_commit_as_approved(pages, approved):
    """GitHub's own rendering of the commit under test; a commit that is not pushed is not known there."""
    commit = os.environ.get("GITHUB_SHA") or subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    try:
        problems = pages.check_github(approved, commit, pictures=False)
    except OSError as error:
        pytest.skip(f"GitHub does not answer for {commit[:10]}: {error}")
    assert problems == []


@pytest.mark.network
def test_pypi_still_renders_markdown_the_way_the_page_was_checked(pages, approved):
    try:
        rule = pages.pypi_rule()
    except OSError as error:
        pytest.skip(f"PyPI's source does not answer: {error}")
    assert rule == approved["pypi_rule"], "PyPI changed its renderer: look at the page, then run tools/check_public_pages.py approve"
