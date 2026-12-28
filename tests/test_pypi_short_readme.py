"""The PyPI description is a page of its own: with pictures, but far smaller than the GitHub README.

PyPI showed the 140,000 character README of 1.6.0.1 as raw text; pages of up to
55,000 characters were shown well. The page of 1.6.0.3 had 1,800 characters and
no picture.
"""
import io
import re
import runpy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SHORT = ROOT / "README_PYPI.rst"
MAX_CHARACTERS = 40_000
MIN_PICTURES = 15
BADGES = ("Platforms", "Python", "PyPI", "Docs", "Tutorials", "DOI", "License")
RAW = "https://raw.githubusercontent.com/EinarOlafsson/spacr/main/"
BLOB = "https://github.com/EinarOlafsson/spacr/blob/main/"
SECTIONS = ["spaCR", "Install", "Quick start", "From images to genes", "More modules",
            "Optical pooled screens", "Documentation and source"]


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


def test_setup_ships_the_short_file_as_the_description(description):
    assert description["long_description"] == SHORT.read_text(encoding="utf-8")
    assert description["long_description_content_type"] == "text/x-rst"


def test_the_description_has_pictures_and_stays_a_page_pypi_can_show(description):
    text = description["long_description"]
    assert len(text) <= MAX_CHARACTERS
    pictures = re.findall(r"image:: (\S+\.(?:jpg|png))", text)
    assert len(pictures) >= MIN_PICTURES
    for badge in BADGES:
        assert text.count(f"|{badge}|") == 2, f"{badge}: shown once and defined once"


def test_the_pictures_and_pages_it_names_are_files_of_the_repository(description):
    text = description["long_description"]
    named = re.findall(re.escape(RAW) + r"(\S+)", text) + re.findall(re.escape(BLOB) + r"([^\s>]+)", text)
    assert named and [path for path in named if not (ROOT / path).is_file()] == []


def test_the_description_has_the_required_sections_in_order(description):
    lines = description["long_description"].splitlines()
    titles = [lines[i - 1] for i in range(1, len(lines))
              if re.fullmatch(r"([=\-~])\1{2,}", lines[i]) and lines[i - 1].strip()]
    assert titles == SECTIONS


def test_images_and_links_are_absolute(description):
    text = description["long_description"]
    images = re.findall(r"(?m)^\.\. (?:\|[^|]+\| )?(?:image|figure)::\s+(\S+)", text)
    targets = re.findall(r"(?m)^\s*:target:\s+(\S+)", text)
    inline = re.findall(r"<([^<>\s]+)>`_", text)
    assert images and targets and inline
    for url in images + targets + inline:
        assert re.match(r"https://", url), url
    assert "raw:: html" not in text
    assert not re.search(r"(?m)^\.\. (?:\|[^|]+\| )?include::", text)


def test_the_description_renders_without_warnings(description):
    from readme_renderer.rst import render

    warnings = io.StringIO()
    html = render(description["long_description"], stream=warnings)
    assert html is not None, warnings.getvalue()
    assert warnings.getvalue() == ""
    assert html.count("<img") >= MIN_PICTURES + len(BADGES)


def test_the_short_file_ships_in_the_sdist():
    manifest = (ROOT / "MANIFEST.in").read_text(encoding="utf-8")
    assert re.search(r"(?m)^include README_PYPI\.rst$", manifest)
