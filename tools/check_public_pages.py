#!/usr/bin/env python3
"""Compare the README on GitHub and the package page on PyPI with their approved layout.

    check_public_pages.py local                    the README of this tree and the page setup.py builds from it
    check_public_pages.py github [--ref REF]       the README as GitHub renders it (its own API), for a branch, tag or commit
    check_public_pages.py pypi [--version X]       the page of a published version, rendered as PyPI does; also reports a change of PyPI's own rule
    check_public_pages.py approve                  record the layout of this tree as the approved one (after the maintainer has seen both pages)

The approved layout lies in tests/data/public_pages/layout.json: the sections of each page in their order and the pictures of its rows of
badges and buttons. A page fails when a section is missing, added or moved, when a badge or button is lost, when it shows markup as text,
or when a picture does not load. PyPI's web page itself asks scripts for a CAPTCHA; its text comes from PyPI's JSON interface and is rendered here
with the renderer PyPI uses. Whether PyPI still uses it that way is read from the source of PyPI (pypi/warehouse).
"""
import argparse
import json
import os
import re
import runpy
import subprocess
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from html import unescape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APPROVED = ROOT / "tests/data/public_pages/layout.json"
REPOSITORY = "EinarOlafsson/spacr"
RAW = f"https://raw.githubusercontent.com/{REPOSITORY}/"
PYPI_RULE = "https://raw.githubusercontent.com/pypi/warehouse/main/warehouse/utils/readme.py"
MARKUP = r"image::|raw:: html|code-block::|^\.\. |:(?:alt|width|target):|\|[A-Za-z][^|\n]*\||```|\]\(http|<(?:img|div|picture|a )|&lt;(?:img|div)|<!--"
GROUPS = ("workflow", "platforms", "databanks")


def fetch(url, accept=None, tries=3):
    """The bytes of ``url``; GitHub's API gets the token of the environment."""
    headers = {"User-Agent": "spacr-page-check"}
    if accept:
        headers["Accept"] = accept
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if token and url.startswith("https://api.github.com/"):
        headers["Authorization"] = f"Bearer {token}"
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as answer:
                return answer.read()
        except urllib.error.HTTPError as error:
            if error.code < 500 or attempt == tries - 1:
                raise
        except OSError:
            if attempt == tries - 1:
                raise


def layout(text):
    """Sections, badges, buttons and number of code blocks of a page, from HTML, Markdown or the README's own source."""
    sections, badges, buttons = [], [], {group: [] for group in GROUPS}
    for source in re.findall(r'(?:src="|data-canonical-src="|image:: )([^"\s]+)', re.sub(r'src="https://camo[^"]*"', "", text)):
        source = unescape(source)
        panel = re.search(r"docs/readme_images/en/([^/]+?)(?:\.desktop)?\.svg", source)
        button = re.search(r"docs/readme_assets/cells/(\w+)/([^?#]+)\.png", source)
        if panel:
            name = re.sub(r"(?:-link)?(?:-\d+)*(?:-link)?(?:-\d+)*$", "", panel[1])
            if not sections or sections[-1] != name:
                sections.append(name)
        elif button and button[1] in buttons:
            if button[2] not in buttons[button[1]]:
                buttons[button[1]].append(button[2])
        elif "img.shields.io" in source and source not in badges:
            badges.append(source)
    return {"sections": list(dict.fromkeys(sections)), "badges": len(badges), "cover": "docs/readme_assets/cover" in text,
            "buttons": {group: sorted(names) for group, names in buttons.items()}}


def compare(page, found, approved):
    """The differences between a page and its approved layout, one line each."""
    problems, want = [], approved[page]
    if found["sections"] != want["sections"]:
        lost = [name for name in want["sections"] if name not in found["sections"]]
        new = [name for name in found["sections"] if name not in want["sections"]]
        problems.append(f"{page}: sections differ from the approved page; missing {lost}, added {new}"
                        + ("" if lost or new else ", order changed"))
    if found["badges"] != want["badges"]:
        problems.append(f"{page}: {found['badges']} badges, approved are {want['badges']}")
    if found["cover"] != want["cover"]:
        problems.append(f"{page}: the cover picture is missing")
    for group, names in want["buttons"].items():
        if found["buttons"][group] != names:
            problems.append(f"{page}: buttons of {group} differ; missing {sorted(set(names) - set(found['buttons'][group]))}, "
                            f"added {sorted(set(found['buttons'][group]) - set(names))}")
    return problems


def shown_as_text(html):
    """Markup a reader would see on a rendered page: text outside of code blocks."""
    text = re.sub(r"<[^>]*>", "", re.sub(r"(?s)<(pre|code)\b.*?</\1>", "", re.sub(r"(?s)<!--.*?-->", "", html)))
    return re.findall(MARKUP, unescape(text), re.M)


def pictures_that_fail(html, base):
    """The addresses of pictures that do not load."""
    sources = {unescape(value) for value in re.findall(r'(?:src|srcset|data-canonical-src)="([^"]+)"', html)}
    sources = {value if value.startswith("http") else base + value.lstrip("/") for value in sources if "camo.githubusercontent" not in value}

    def loads(url):
        try:
            return None if fetch(url) else url
        except Exception as error:
            return f"{url} ({error})"

    with ThreadPoolExecutor(6) as pool:
        return sorted(filter(None, pool.map(loads, sorted(sources))))


def built_page():
    """The PyPI page that setup.py of this tree builds."""
    import setuptools

    original, setuptools.setup = setuptools.setup, lambda **kwargs: None
    try:
        return runpy.run_path(str(ROOT / "setup.py"))["long_description_for"](ROOT)
    finally:
        setuptools.setup = original


def as_pypi(text):
    """Markdown rendered with PyPI's renderer."""
    import readme_renderer.markdown

    html = readme_renderer.markdown.render(text)
    if html is None:
        raise SystemExit("install readme-renderer[md] to render the page as PyPI does")
    return html


def check_local(approved):
    return (compare("github", layout((ROOT / "README.rst").read_text(encoding="utf-8")), approved)
            + compare("pypi", layout(built_page()), approved))


def check_github(approved, ref, pictures=True):
    html = fetch(f"https://api.github.com/repos/{REPOSITORY}/readme?ref={ref}", "application/vnd.github.html").decode("utf-8")
    problems = compare("github", layout(html), approved)
    problems += [f"github: shows markup as text: {found[:80]!r}" for found in shown_as_text(html)[:5]]
    if pictures:
        problems += [f"github: picture does not load: {url}" for url in pictures_that_fail(html, f"{RAW}{ref}/")]
    return problems


def pypi_rule():
    """The part of PyPI's source that chooses the renderer, without comments and blank lines."""
    source = fetch(PYPI_RULE).decode("utf-8")
    return [line.rstrip() for line in source.splitlines() if line.strip() and not line.strip().startswith("#")]


def check_pypi(approved, version=None, pictures=True):
    data = json.loads(fetch("https://pypi.org/pypi/spacr/" + (f"{version}/" if version else "") + "json"))["info"]
    problems = []
    if data["description_content_type"] != "text/markdown":
        problems.append(f"pypi: the page is declared as {data['description_content_type']}; PyPI shows only Markdown as a page")
    html = as_pypi(data["description"])
    problems += compare("pypi", layout(html), approved)
    problems += [f"pypi: shows markup as text: {found[:80]!r}" for found in shown_as_text(html)[:5]]
    if pictures:
        problems += [f"pypi: picture does not load: {url}" for url in pictures_that_fail(html, RAW + "main/")]
    if pypi_rule() != approved["pypi_rule"]:
        problems.append(f"pypi: PyPI changed how it renders descriptions ({PYPI_RULE}); look at https://pypi.org/project/spacr/ and, "
                        "when the page is right, record the new rule with: check_public_pages.py approve")
    return problems


def approve():
    record = {"github": layout((ROOT / "README.rst").read_text(encoding="utf-8")), "pypi": layout(built_page()), "pypi_rule": pypi_rule()}
    APPROVED.parent.mkdir(parents=True, exist_ok=True)
    APPROVED.write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"recorded {len(record['github']['sections'])} sections for GitHub and {len(record['pypi']['sections'])} for PyPI")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("page", choices=("local", "github", "pypi", "approve"))
    parser.add_argument("--ref", default="main")
    parser.add_argument("--version")
    args = parser.parse_args(argv)
    if args.page == "approve":
        return approve()
    approved = json.loads(APPROVED.read_text(encoding="utf-8"))
    problems = {"local": lambda: check_local(approved), "github": lambda: check_github(approved, args.ref),
                "pypi": lambda: check_pypi(approved, args.version)}[args.page]()
    for line in problems:
        print(f"::error::{line}" if os.environ.get("GITHUB_ACTIONS") else line)
    print(f"{args.page}: " + (f"{len(problems)} problems" if problems else "as approved"))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
