"""PyPI shows the page as GitHub shows the README: rows, widths, a desktop and a phone layout.

Since 7 December 2026 PyPI shows a reStructuredText description as raw text
(pypi/warehouse pull request 21101, issue 21102), whatever its length, and
``twine check`` does not report it. These tests render the page the way PyPI
does and look at what a reader sees. In the release job they also compare the
description inside the built wheel and sdist.
"""
import os
import re
import runpy
import sys
import tarfile
import zipfile
from email import message_from_string
from email.message import EmailMessage
from html.parser import HTMLParser
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CLASSES = {"hide-below-desktop": ".desktop.svg", "hide-on-desktop": ".svg"}
VOID = ("img", "br", "hr", "col", "input")
RAW_MARKUP = r"image::|code-block::|:(?:alt|width|target):|\|[^|\n]+\||```|\]\(|<img|<div|<!--"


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


def _as_pypi(text, content_type):
    """``render`` of warehouse/utils/readme.py as of 29 December 2026."""
    import readme_renderer.markdown
    import readme_renderer.txt

    message = EmailMessage()
    message["content-type"] = content_type
    kind = message.get_content_type()
    if kind == "text/markdown":
        return readme_renderer.markdown.render(text)
    return f"<pre>{readme_renderer.txt.render(text)}</pre>"


class Page(HTMLParser):
    """The pictures, links and visible text of a rendered page; each picture knows the class of its row."""

    def __init__(self, html):
        super().__init__()
        self.images, self.links, self.text, self.open = [], [], [], []
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if tag == "img":
            row = [entry[1] for entry in self.open if entry[1] in CLASSES]
            self.images.append({**values, "row": row[-1] if row else None,
                                "linked": any(entry[0] == "a" for entry in self.open)})
        elif tag not in VOID:
            self.open.append((tag, values.get("class")))
        if tag == "a" and values.get("href"):
            self.links.append(values["href"])

    def handle_endtag(self, tag):
        if any(entry[0] == tag for entry in self.open):
            while self.open.pop()[0] != tag:
                pass

    def handle_data(self, data):
        self.text.append(data)


@pytest.fixture(scope="module")
def page(description):
    if sys.platform == "win32" and sys.version_info < (3, 14):
        pytest.importorskip("comrak", reason="no Windows wheel of comrak below Python 3.14")
    if os.environ.get("SPACR_PYPI_DIST_DIR"):
        pytest.importorskip("comrak", reason="the release job installs no Markdown renderer; tests.yml does")
    pytest.importorskip("readme_renderer")
    html = _as_pypi(description["long_description"], description["long_description_content_type"])
    assert html is not None, "readme_renderer has no Markdown renderer: install readme-renderer[md]"
    return Page(html)


def test_the_built_packages_carry_the_page(description):
    assert description["long_description_content_type"] == "text/markdown"
    assert description["long_description"].count("<img") > 100
    folder = os.environ.get("SPACR_PYPI_DIST_DIR")
    if folder is None:
        return
    wheels, sources = list(Path(folder).glob("*.whl")), list(Path(folder).glob("*.tar.gz"))
    assert len(wheels) == len(sources) == 1, folder
    with zipfile.ZipFile(wheels[0]) as wheel:
        names = [name for name in wheel.namelist() if name.endswith(".dist-info/METADATA")]
        found = [wheel.read(names[0]).decode("utf-8")]
    with tarfile.open(sources[0], "r:gz") as source:
        names = [name for name in source.getnames() if name.count("/") == 1 and name.endswith("/PKG-INFO")]
        found.append(source.extractfile(names[0]).read().decode("utf-8"))
    for text in found:
        metadata = message_from_string(text)
        assert metadata["Description-Content-Type"] == "text/markdown"
        assert metadata.get_payload() == description["long_description"]


def test_each_layout_has_its_own_drawings(page, description):
    assert len(page.images) == description["long_description"].count("<img")
    for name, suffix in CLASSES.items():
        shown = [image["src"] for image in page.images if image["row"] == name]
        assert len(shown) > 30 and all(source.endswith(suffix) for source in shown)
    phone = [image["src"] for image in page.images if image["row"] == "hide-on-desktop"]
    assert not any(source.endswith(".desktop.svg") for source in phone)


def test_pictures_keep_their_width_text_and_link(page):
    for image in page.images:
        assert image.get("alt") and image["linked"], image
        assert "img.shields.io" in image["src"] or re.fullmatch(r"[\d.]+%", image["width"]), image


def test_the_pictures_of_a_row_fit_beside_each_other(description):
    """On a phone the rows of buttons are drawn to stand below one another."""
    rows = re.findall(r'(?m)^<div(?: class="hide-below-desktop")?>(.*)</div>$', description["long_description"])
    assert len(rows) > 30
    for row in rows:
        assert sum(map(float, re.findall(r'width="([\d.]+)%"', row))) <= 100, row[:200]


def test_a_code_block_does_not_touch_the_panel_after_it(description):
    after = re.findall(r"(?m)^```\n\n(.*)$", description["long_description"])
    assert len(after) >= 7 and set(after) == {"<div><br></div>"}


def test_a_reader_sees_no_markup(page):
    assert re.findall(RAW_MARKUP, "".join(page.text)) == []


def test_the_same_page_declared_as_restructuredtext_would_be_raw_text(description):
    pytest.importorskip("readme_renderer")
    raw = Page(_as_pypi(description["long_description"], "text/x-rst"))
    assert raw.images == [] and raw.links == [] and re.findall(RAW_MARKUP, "".join(raw.text))
