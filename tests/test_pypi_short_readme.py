"""The PyPI description is a short page of its own, with a pinned size and shape."""
import io
import re
import runpy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SHORT = ROOT / "README_PYPI.rst"
MAX_BYTES = 4096
MAX_LINES = 80
SECTIONS = ["spaCR", "Install", "Quick start", "Documentation and source"]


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


def test_the_description_stays_a_short_page(description):
    text = description["long_description"]
    assert len(text.encode("utf-8")) <= MAX_BYTES
    assert len(text.splitlines()) <= MAX_LINES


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
    assert 'src="https://' in html


def test_the_short_file_ships_in_the_sdist():
    manifest = (ROOT / "MANIFEST.in").read_text(encoding="utf-8")
    assert re.search(r"(?m)^include README_PYPI\.rst$", manifest)
