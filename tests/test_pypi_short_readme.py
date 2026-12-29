"""The PyPI description is a page of its own, in Markdown, and is shown as a page.

Since 7 December 2026 PyPI shows a reStructuredText description as raw text
(pypi/warehouse pull request 21101, issue 21102), whatever its length, and
``twine check`` does not report it. These tests render the page the way PyPI
does and look at what a reader sees.
"""
import re
import runpy
import sys
from email.message import EmailMessage
from html.parser import HTMLParser
from pathlib import Path

import pytest
import readme_renderer.markdown
import readme_renderer.txt

ROOT = Path(__file__).resolve().parents[1]
SHORT = ROOT / "README_PYPI.md"
MAX_CHARACTERS = 40_000
SLIDES, ICONS, BADGES = 5, 12, 14
RAW = "https://raw.githubusercontent.com/EinarOlafsson/spacr/main/"
BLOB = "https://github.com/EinarOlafsson/spacr/blob/main/"
SECTIONS = ["spaCR", "Install", "Quick start", "From images to genes", "More modules",
            "Optical pooled screens", "Documentation and source"]
RAW_MARKUP = r"image::|list-table::|code-block::|:(?:alt|width|target):|\|[^|\n]+\||```|``|\]\(|<img|<!--"


def _as_pypi(text, content_type):
    """``render`` of warehouse/utils/readme.py as of 29 December 2026."""
    message = EmailMessage()
    message["content-type"] = content_type
    kind = message.get_content_type()
    if kind == "text/x-rst":
        kind = "text/plain"
    if kind == "text/markdown":
        return readme_renderer.markdown.render(text)
    return f"<pre>{readme_renderer.txt.render(text)}</pre>"


class Page(HTMLParser):
    """The pictures, links, headings and visible text of a rendered page."""

    def __init__(self, html):
        super().__init__()
        self.images, self.links, self.titles, self.text, self.open = [], [], [], [], []
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if tag == "img":
            self.images.append({**values, "linked": "a" in self.open})
        elif tag not in ("br", "hr", "input", "col"):
            self.open.append(tag)
        if tag == "a" and values.get("href"):
            self.links.append(values["href"])
        if tag in ("h1", "h2"):
            self.titles.append("")

    def handle_endtag(self, tag):
        if tag in self.open:
            while self.open.pop() != tag:
                pass

    def handle_data(self, data):
        self.text.append(data)
        if {"h1", "h2"} & set(self.open):
            self.titles[-1] += data


@pytest.fixture(scope="module")
def description():
    import setuptools

    captured, original = {}, setuptools.setup
    setuptools.setup = lambda **kwargs: captured.update(kwargs)
    try:
        runpy.run_path(str(ROOT / "setup.py"))
    finally:
        setuptools.setup = original
    return captured


@pytest.fixture(scope="module")
def page(description):
    if sys.platform == "win32" and sys.version_info < (3, 14):
        pytest.importorskip("comrak", reason="no Windows wheel of comrak below Python 3.14")
    html = _as_pypi(description["long_description"],
                    description["long_description_content_type"])
    assert html is not None, "readme_renderer has no Markdown renderer: install readme-renderer[md]"
    return Page(html)


def test_setup_ships_the_page_as_markdown(description):
    text, short = description["long_description"], SHORT.read_text(encoding="utf-8")
    assert text.startswith(short)
    assert re.fullmatch(r"(?:\n<!-- Built from https://\S+ -->\n)?", text[len(short):])
    assert description["long_description_content_type"] == "text/markdown"
    assert len(description["long_description"]) <= MAX_CHARACTERS


def test_a_reader_sees_pictures_links_and_headings(page):
    sources = [image["src"] for image in page.images]
    assert sum("/deck/slides/" in source for source in sources) == SLIDES
    assert sum("/icons/workflow/" in source for source in sources) == ICONS
    assert sum("img.shields.io" in source for source in sources) == BADGES
    assert len(sources) == SLIDES + ICONS + BADGES
    assert all(image.get("alt") for image in page.images)
    assert all(image["linked"] for image in page.images if "/icons/" not in image["src"])
    assert [title.strip() for title in page.titles] == SECTIONS


def test_the_widths_of_the_pictures_are_kept(page):
    widths = {image["src"]: image.get("width") for image in page.images}
    assert {width for source, width in widths.items() if "/deck/slides/" in source} == {"920"}
    assert {width for source, width in widths.items() if "/icons/" in source} == {"48"}


def test_a_reader_sees_no_markup(page):
    assert re.findall(RAW_MARKUP, "".join(page.text)) == []


def test_the_same_page_declared_as_restructuredtext_would_be_raw_text(description):
    raw = Page(_as_pypi(description["long_description"], "text/x-rst"))
    assert raw.images == [] and raw.links == []
    assert re.findall(RAW_MARKUP, "".join(raw.text))


def test_images_and_links_are_absolute(page):
    anchors = [link for link in page.links if link.startswith("#user-content-")]
    assert len(anchors) in (0, len(SECTIONS)), "only the headings link within the page, from readme_renderer 45 on"
    for url in [image["src"] for image in page.images] + [link for link in page.links if link not in anchors]:
        assert url.startswith("https://"), url


def test_the_pictures_and_pages_it_names_are_files_of_the_repository(description):
    named = re.findall("(?:" + re.escape(RAW) + "|" + re.escape(BLOB) + r')([^\s>")]+)',
                       description["long_description"])
    assert len(named) >= SLIDES + ICONS
    assert [path for path in named if not (ROOT / path).is_file()] == []


def test_the_page_ships_in_the_sdist():
    manifest = (ROOT / "MANIFEST.in").read_text(encoding="utf-8")
    assert re.search(r"(?m)^include README_PYPI\.md$", manifest)
