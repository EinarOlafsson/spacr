"""Instruction 123: every installer version stays reachable, on one page.

Nothing is being deleted -- ``release.yml`` uploads with ``--clobber``, which
only overwrites assets *within one tag*, and every release still carries its
assets. What disappears is the LINK: ``packaging/release.py collect`` rewrites
the README's three installer URLs to the version being released, so the moment
a new version ships there is no path anywhere in the project to the previous
one. The archive page is that path.

These tests are about the two ways such a page rots:

* it stops being generated, and a release adds no row -- so the generator is
  driven against a fabricated release list, which is what a release looks like
  before it happens;
* it links to files that are not there -- so the committed page's links are
  checked against the live releases, in the one test here that needs network.

The version-pinning claim the page makes is checked too. An online installer
downloads the package at install time; if it resolved "the latest spacr"
rather than the version it was built for, an archived 1.4.9.9 installer would
hand over the current release while displaying the old version number, and an
archive whose entire purpose is getting an old version back would be lying.
"""
from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs" / "source" / "installers.rst"
README = ROOT / "README.rst"


def _release_helper():
    """Import ``packaging/release.py`` by path.

    ``packaging`` is also the name of an installed distribution that
    ``release.py`` itself imports (``packaging.version``), so it cannot be
    imported as a package from here without shadowing it.
    """
    spec = importlib.util.spec_from_file_location(
        "spacr_release_helper", ROOT / "packaging" / "release.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


#: The published assets keep the spelling they were published under, which is
#: why ``tests/test_the_name_is_spaCR.py`` exempts ``releases/download/``
#: lines -- and why this template is one physical line.
ASSET_URL = "https://github.com/EinarOlafsson/spacr/releases/download/v{version}/SpaCR-{version}-{suffix}"  # noqa: E501


def _release(tag, *suffixes):
    version = tag.lstrip("v")
    urls = [ASSET_URL.format(version=version, suffix=suffix)
            for suffix in suffixes]
    return {
        "tag_name": tag,
        "assets": [{"name": url.rsplit("/", 1)[-1],
                    "browser_download_url": url} for url in urls],
    }


ALL_THREE = ("Linux-x86_64-Online.run", "macOS-Universal-Online.pkg",
             "Windows-Online-Setup.exe")


def _image_targets(text):
    """Return ``substitution name -> target`` for linked RST images."""
    targets = {}
    current = None
    for line in text.splitlines():
        match = re.match(r"\.\. \|([^|]+)\| image::", line)
        if match:
            current = match.group(1)
        elif current and line.startswith("   :target: "):
            targets[current] = line.removeprefix("   :target: ")
        elif not line.strip():
            current = None
    return targets


def test_public_downloads_exclude_drafts_prereleases_and_preserve_partial_history():
    helper = _release_helper()
    releases = [_release("v1.5.0.9", *ALL_THREE),
                dict(_release("v2.0.0", *ALL_THREE), draft=True),
                dict(_release("v1.6.0", *ALL_THREE), prerelease=True),
                _release("v1.5.1", ALL_THREE[0])]
    assert helper.published_installer_version(releases)[0] == "1.5.0.9"
    assert [v for v, _ in helper.installer_index_rows(releases)] == ["1.5.1", "1.5.0.9"]


def test_audit_rejects_a_stale_site_even_when_repository_sources_are_consistent(tmp_path):
    helper = _release_helper()
    import shutil
    shutil.copy(ROOT / "README.rst", tmp_path / "README.rst")
    locales = tmp_path / "docs/i18n/readme"
    locales.mkdir(parents=True)
    for code in helper.LOCALIZED_README_CODES:
        shutil.copy(ROOT / f"docs/i18n/readme/README.{code}.rst", locales)
    old = [_release("v1.5.0.8", *ALL_THREE)]
    releases = [_release("v1.5.0.9", *ALL_THREE), *old]
    before = {p: p.read_text(encoding="utf-8") for p in [tmp_path / "README.rst", *locales.glob("*.rst")]}
    helper.sync_published_installer_links(tmp_path, releases)
    assert helper.audit_installer_publication(tmp_path, releases) == []
    for path, text in before.items():
        after = path.read_text(encoding="utf-8")
        assert after.split(helper.README_BEGIN)[0] == text.split(helper.README_BEGIN)[0]
        assert after.split(helper.README_END)[1] == text.split(helper.README_END)[1]
    from docutils.core import publish_parts
    stale_html = publish_parts(helper.render_installer_index(old, "1.5.0.8"),
                               writer_name="html")["html_body"]
    errors = helper.audit_installer_publication(tmp_path, releases, site_html=stale_html)
    missing = [error for error in errors if "Missing published installer:" in error]
    assert len(missing) == 3
    assert all("Public website:" in error and "/v1.5.0.9/" in error for error in missing)
    assert len(errors) == 4
    assert "Archive current marker ['1.5.0.8']" in errors[-1]


def test_archive_current_version_comes_from_published_assets_not_next_package(tmp_path):
    helper = _release_helper()
    setup = tmp_path / "setup.py"
    setup.write_text('VERSION = "9.0.0"\n', encoding="utf-8")
    output = tmp_path / "installers.rst"
    helper.write_installer_index(output, setup, [_release("v1.5.0.9", *ALL_THREE)])
    assert "1.5.0.9 (current)" in output.read_text(encoding="utf-8")
    assert "9.0.0" not in output.read_text(encoding="utf-8")


def test_published_sync_validates_every_translation_before_writing(tmp_path):
    helper = _release_helper()
    readme = tmp_path / "README.rst"
    readme.write_text((ROOT / "README.rst").read_text(encoding="utf-8"), encoding="utf-8")
    original = readme.read_bytes()
    with pytest.raises(FileNotFoundError):
        helper.sync_published_installer_links(tmp_path, [_release("v1.5.0.9", *ALL_THREE)])
    assert readme.read_bytes() == original
    assert not (tmp_path / helper.INSTALLER_INDEX_PATH).exists()


def test_release_fetch_follows_pagination_without_advertising_private_drafts(monkeypatch):
    import io
    import json
    helper = _release_helper()
    first = io.BytesIO(json.dumps([_release("v1.5.0.9", *ALL_THREE)]).encode())
    first.headers = {"Link": '<https://api.github.com/repos/EinarOlafsson/spacr/releases?page=2>; rel="next"'}
    second = io.BytesIO(json.dumps([_release("v1.5.0.8", *ALL_THREE),
                                 dict(_release("v2.0.0", *ALL_THREE), draft=True)]).encode())
    second.headers = {}
    responses = iter([first, second])
    calls = []
    def open_page(request, **kwargs):
        calls.append(request.full_url)
        return next(responses)
    monkeypatch.setattr("urllib.request.urlopen", open_page)
    assert [r["tag_name"] for r in helper.fetch_releases()] == ["v1.5.0.9", "v1.5.0.8"]
    assert len(calls) == 2


# ---------------------------------------------------------------------------
# the generator
# ---------------------------------------------------------------------------

def test_a_new_release_adds_a_row_without_anyone_editing_the_page():
    """The failure that produced this request was a hand-maintained list.

    A table of download links typed by hand is a table that is wrong one
    release later, so the only thing that may decide the rows is the release
    list itself.
    """
    R = _release_helper()
    before = R.render_installer_index(
        [_release("v1.5.0.4", *ALL_THREE), _release("v1.5.0.1", *ALL_THREE)],
        "1.5.0.4")
    after = R.render_installer_index(
        [_release("v1.5.0.5", *ALL_THREE),
         _release("v1.5.0.4", *ALL_THREE),
         _release("v1.5.0.1", *ALL_THREE)],
        "1.5.0.5")

    assert "1.5.0.5" not in before
    assert after.count("/download/v1.5.0.5/") == 3
    # and the row that used to be current is still there, no longer marked
    assert "1.5.0.4 (current)" in before
    assert "1.5.0.4 (current)" not in after
    assert "1.5.0.5 (current)" in after
    assert "1.5.0.4" in after


def test_the_just_built_release_is_added_before_github_publishes_it(tmp_path):
    R = _release_helper()
    setup = tmp_path / "setup.py"
    setup.write_text('VERSION = "2.0.0"\n', encoding="utf-8")
    installers = tmp_path / "application"
    installers.mkdir()
    for suffix in ALL_THREE:
        (installers / f"spaCR-2.0.0-{suffix}").write_bytes(b"installer")
    output = tmp_path / "installers.rst"

    R.write_installer_index(
        output,
        setup,
        [_release("v1.5.0.4", *ALL_THREE)],
        installers,
    )

    page = output.read_text(encoding="utf-8")
    assert "2.0.0 (current)" in page
    assert page.count("/download/v2.0.0/") == 3
    assert "1.5.0.4" in page


def test_the_table_is_newest_first_whatever_order_github_answers_in():
    """GitHub returns releases by creation date, which is not version order
    once a patch is published out of band."""
    R = _release_helper()
    rows = R.installer_index_rows([
        _release("v1.4.9.9", *ALL_THREE),
        _release("v1.5.0.4", *ALL_THREE),
        _release("v1.5.0.1", *ALL_THREE),
    ])
    assert [version for version, _ in rows] == ["1.5.0.4", "1.5.0.1", "1.4.9.9"]


def test_a_release_that_shipped_no_installer_is_not_given_a_row():
    """1.3.5, 1.3.6 and 1.4.9.8 predate the packaging work.

    Verified against the live release list rather than assumed: they carry
    wheels and sdists and no native installers at all. A row of three empty
    cells on a page whose whole subject is installers only invites the click
    that finds nothing.
    """
    R = _release_helper()
    rows = R.installer_index_rows([
        _release("v1.5.0.4", *ALL_THREE),
        {"tag_name": "v1.4.9.8", "assets": [
            {"name": "spacr-1.4.9.8-py3-none-any.whl",
             "browser_download_url": "https://example.invalid/w.whl"}]},
        {"tag_name": "v1.3.5", "assets": []},
    ])
    assert [version for version, _ in rows] == ["1.5.0.4"]


def test_a_platform_missing_from_one_release_gets_an_empty_cell():
    """Per release, not per history: a release that shipped two of the three
    keeps its row, and the third column is blank rather than a dead link."""
    R = _release_helper()
    page = R.render_installer_index(
        [_release("v2.0.0", "Linux-x86_64-Online.run",
                  "Windows-Online-Setup.exe")],
        "2.0.0")

    row = [line for line in page.splitlines()
           if line.startswith("   * - 2.0.0")]
    assert row, page
    body = page.split("   * - 2.0.0", 1)[1]
    cells = [line.strip() for line in body.splitlines() if line.startswith("     - ")]
    assert len(cells) == 3
    assert cells[0] == "- |Linux-2-0-0|"        # Linux
    assert cells[1] == "-"                      # macOS: empty, not a link
    assert cells[2] == "- |Windows-2-0-0|"      # Windows
    targets = _image_targets(page)
    assert targets["Linux-2-0-0"].endswith("Linux-x86_64-Online.run")
    assert targets["Windows-2-0-0"].endswith("Windows-Online-Setup.exe")
    assert "MacOS-2-0-0" not in targets


def test_a_release_that_ships_installers_under_an_unreadable_tag_is_refused():
    """Dropping it would be a missing row on a page nobody re-reads."""
    R = _release_helper()
    with pytest.raises(ValueError, match="not a version"):
        R.installer_index_rows([_release("nightly", *ALL_THREE)])


def test_the_page_renders_without_a_docutils_warning():
    """Every row reuses the same three link labels.

    A *named* target repeated with a different URL is a duplicate-target
    error, so the rows must use anonymous references. The page is only ever
    seen after Sphinx has rendered it, and the docs build does not fail on
    warnings, so a broken table would publish looking like a broken table.
    """
    import io

    from docutils.core import publish_doctree

    R = _release_helper()
    page = R.render_installer_index(
        [_release("v1.5.0.4", *ALL_THREE),
         _release("v1.5.0.1", *ALL_THREE),
         _release("v1.4.9.9", "Linux-x86_64-Online.run")],
        "1.5.0.4")

    warnings = io.StringIO()
    publish_doctree(page, settings_overrides={
        "report_level": 2, "halt_level": 5, "warning_stream": warnings,
        "file_insertion_enabled": False})
    assert warnings.getvalue() == ""


def test_the_column_headers_are_the_readme_icons_and_not_a_second_copy():
    """One glyph set, one place it is drawn -- a second copy is a second
    thing to restyle, and the two would drift."""
    R = _release_helper()
    page = R.render_installer_index([_release("v1.5.0.4", *ALL_THREE)], "1.5.0.4")

    for _key, stem, _alt in R.README_ICONS:
        assert f"{R.README_ICON_ROOT}/{stem}.png" in page
    assert page.index("|Linux|") < page.index("|MacOS|") < page.index("|Windows|")


# ---------------------------------------------------------------------------
# the committed page
# ---------------------------------------------------------------------------

def _committed_rows():
    """``[(version, [cell, cell, cell])]`` read back out of the page."""
    rows = []
    for block in PAGE.read_text(encoding="utf-8").split("   * - ")[1:]:
        lines = block.splitlines()
        version = lines[0].replace("(current)", "").strip()
        cells = [line[len("     - "):].strip() for line in lines[1:]
                 if line.startswith("     - ")]
        rows.append((version, cells, "(current)" in lines[0]))
    return rows[1:]          # the first block is the header row


def test_the_committed_page_marks_the_version_the_readme_advertises():
    """Archive current means published; a newer README is a prepared candidate."""
    R = _release_helper()
    readme = (ROOT / "README.rst").read_text(encoding="utf-8")
    advertised = set()
    for _label, suffix in R.PLATFORMS:
        matches = list(R._installer_url_pattern(suffix).finditer(readme))
        assert len(matches) == 1, (suffix, len(matches))
        match = matches[0]
        assert match.group("tag_version") == match.group("file_version")
        advertised.add(match.group("tag_version"))
    assert len(advertised) == 1
    marked = [version for version, _cells, is_current in _committed_rows()
              if is_current]
    assert len(marked) == 1
    targets = _image_targets(PAGE.read_text(encoding="utf-8"))
    releases = [{"tag_name": f"v{version}", "assets": [
        {"name": targets[cell.strip("|")].rsplit("/", 1)[-1],
         "browser_download_url": targets[cell.strip("|")]}
        for cell in cells if cell]}
        for version, cells, _current in _committed_rows()]
    assert marked == [R.published_installer_version(releases)[0]]
    errors = R.audit_installer_sources(ROOT, releases)
    assert not errors, "\n".join(errors)


def test_every_link_in_a_row_belongs_to_that_row_s_version():
    """The failure this page exists to prevent, one level in.

    A row whose cells point at a different release is worse than no archive:
    the reader believes they have downloaded 1.4.9.9 and has 1.5.0.4.
    """
    rows = _committed_rows()
    targets = _image_targets(PAGE.read_text(encoding="utf-8"))
    assert rows, "the committed page has no rows"
    for version, cells, _ in rows:
        assert len(cells) == 3, (version, cells)
        for cell in cells:
            if not cell:
                continue
            substitution = cell.strip("|")
            url = targets[substitution]
            assert f"/download/v{version}/" in url, (version, url)
            assert f"-{version}-" in url, (version, url)


def test_the_committed_page_is_newest_first():
    """Newest first was the shape asked for, and a page that drifts out of
    order reads as a page nobody regenerates."""
    from packaging.version import Version

    versions = [Version(version) for version, _c, _m in _committed_rows()]
    assert versions == sorted(versions, reverse=True)
    assert len(set(versions)) == len(versions)


def test_every_archived_installer_is_retained_in_the_application_folder():
    """The repository copy is an archive, not a latest-version cache."""
    targets = _image_targets(PAGE.read_text(encoding="utf-8"))
    retained = {
        path.name.lower()
        for path in (ROOT / "spacr" / "application").iterdir()
        if path.is_file()
    }
    release_targets = [
        url for url in targets.values()
        if "/releases/download/" in url
    ]
    assert release_targets
    for url in release_targets:
        assert url.rsplit("/", 1)[-1].lower() in retained


def test_the_page_is_in_the_toctree_and_the_readme_points_at_it():
    """A page nothing links to is a page nobody reaches. The README's icons
    keep pointing at the latest; this is where someone goes for anything
    else.

    2026-10-12: the maintainer removed the README's "Earlier spaCR
    installers" button, so the pointer is one hop away now: the README links
    the installer guide, and the guide links this archive. 2026-10-16 (item
    703): the default-branch README links the nightly guide, so the update,
    reinstall and uninstall instructions it shows are the current ones."""
    index = (ROOT / "docs" / "source" / "index.rst").read_text(encoding="utf-8")
    assert re.search(r"^\s+installers$", index, re.MULTILINE)
    readme = README.read_text(encoding="utf-8")
    assert re.search(r'href="(?:https://github\.com/EinarOlafsson/spacr/blob/nightly/)?'
                     r'docs/source/installer_guide\.rst"', readme), (
        "the README links the current installer guide")
    guide = (ROOT / "docs" / "source" / "installer_guide.rst").read_text(
        encoding="utf-8")
    assert ":doc:`installer archive <installers>`" in guide


@pytest.mark.parametrize("script,pattern", [
    ("install_spacr_unix.sh", r'PACKAGE_SPEC="spacr==\$DEFAULT_SPACR_VERSION"'),
    ("install_spacr_windows.ps1", r'\$PackageSpec = "spacr==\$Version"'),
])
def test_an_archived_installer_installs_its_own_version(script, pattern):
    """The claim the page makes, checked in the templates that make it.

    An online installer downloads the package at install time. Resolving "the
    latest spacr" instead would mean an archived 1.4.9.9 installer installs
    the current release while displaying 1.4.9.9 -- and the user believes they
    have reproduced an old run and has not. Both templates pin the version
    they were built for.
    """
    text = (ROOT / "packaging" / "online" / script).read_text(encoding="utf-8")
    assert re.search(pattern, text), f"{script} no longer pins its version"


@pytest.mark.network
def test_download_entry_points_match_the_published_release_catalog():
    """Check prepared source links and the actual published archive/site."""
    import urllib.error
    import urllib.request
    helper = _release_helper()
    try:
        releases = helper.fetch_releases()
        with urllib.request.urlopen(
                "https://einarolafsson.github.io/spacr/installers.html", timeout=30) as response:
            html = response.read().decode("utf-8")
    except urllib.error.HTTPError as error:
        if error.code in (403, 429) or error.code >= 500:
            # Unauthenticated GitHub API rate limits answer 403/429; 5xx is
            # an outage. Neither says anything about the published catalog.
            pytest.skip(f"Publication endpoint unavailable ({error.code}): "
                        f"{error.url}")
        pytest.fail(f"Publication endpoint answered {error.code}: {error.url}")
    except OSError as error:
        pytest.skip(f"Publication endpoints unreachable: {error}")
    errors = helper.audit_installer_sources(ROOT, releases, site_html=html)
    site_errors = [e for e in errors if e.startswith("Public website:")]
    repo_errors = [e for e in errors if e not in site_errors]
    assert not repo_errors, "\n".join(repo_errors)   # the repo page stays exact
    if site_errors:
        # The live site is rebuilt by the release workflow AFTER the release
        # it describes is published, and that workflow requires this test to
        # pass first. So while the repo version is newer than the newest
        # published release (the next release is pending), the site may miss
        # exactly that newest published release. Anything else still fails.
        from packaging.version import InvalidVersion, Version

        def version(release):
            """The release's version, or None for a tag that is not one
            (the ``example-data`` release holds the example screen)."""
            try:
                return Version(str(release.get("tag_name") or "v0").lstrip("v"))
            except InvalidVersion:
                return None

        newest = max((r for r in releases if version(r) is not None),
                     default=None, key=version)
        lagging = False
        if newest is not None:
            pending = Version(helper.read_version(ROOT / "setup.py")) > Version(
                str(newest.get("tag_name")).lstrip("v"))
            older = [r for r in releases if r is not newest]
            rest = helper.audit_installer_sources(ROOT, older, site_html=html)
            lagging = pending and not [e for e in rest
                                       if e.startswith("Public website:")]
        assert lagging, "\n".join(site_errors)


@pytest.mark.network
def test_every_link_on_the_page_is_live():
    """A link table that is not verified is a link table with dead entries.

    Skips rather than fails when GitHub is unreachable, which is what the
    ``network`` marker means here.
    """
    import urllib.error
    import urllib.request

    urls = [
        url for url in _image_targets(PAGE.read_text(encoding="utf-8")).values()
        if url.startswith("https://github.com/")
    ]
    assert len(urls) >= 3, "the page has no download links to check"

    for url in urls:
        request = urllib.request.Request(url, method="HEAD")
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                assert response.status == 200, f"{url} answered {response.status}"
        except urllib.error.HTTPError as error:
            if error.code >= 500 or error.code == 429:
                pytest.skip(f"GitHub asset service unavailable: {url} answered {error.code}")
            pytest.fail(f"{url} answered {error.code}")
        except OSError as error:                          # no network
            pytest.skip(f"GitHub unreachable: {error}")


@pytest.fixture
def prepared_installer_source(tmp_path):
    import shutil
    helper = _release_helper()
    releases = [_release("v1.5.1.5", *ALL_THREE)]
    (tmp_path / "setup.py").write_text('VERSION = "1.5.1.6"\n', encoding="utf-8")
    paths = [Path("README.rst"), *(Path("docs/i18n/readme") / f"README.{code}.rst"
                                  for code in helper.LOCALIZED_README_CODES)]
    for relative in paths:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, path)
        helper._replace_readme_block(path, helper._readme_links("1.5.1.6", "main"))
    archive = tmp_path / helper.INSTALLER_INDEX_PATH
    archive.parent.mkdir(parents=True, exist_ok=True)
    archive.write_text(helper.render_installer_index(releases, "1.5.1.5"), encoding="utf-8")
    from docutils.core import publish_parts
    html = publish_parts(archive.read_text(encoding="utf-8"), writer_name="html")["html_body"]
    return helper, tmp_path, releases, html


def test_prepublication_sources_require_candidate_links_and_actual_published_history(
        prepared_installer_source):
    helper, root, releases, html = prepared_installer_source
    before = {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}
    assert helper.audit_installer_sources(root, releases, site_html=html) == []
    published_errors = helper.audit_installer_publication(root, releases, site_html=html)
    assert len(published_errors) == 60
    assert sum("Missing published installer:" in error for error in published_errors) == 30
    assert sum("Unexpected or stale installer:" in error for error in published_errors) == 30
    assert all(path.read_bytes() == content for path, content in before.items())


@pytest.mark.parametrize("fault", ["stale", "other-language", "malformed", "duplicate", "host"])
def test_prepublication_source_checks_reject_invalid_candidate_downloads(
        prepared_installer_source, fault):
    helper, root, releases, html = prepared_installer_source
    path = root / ("docs/i18n/readme/README.fr.rst" if fault == "other-language" else "README.rst")
    text = path.read_text(encoding="utf-8")
    if fault in ("stale", "other-language"):
        text = text.replace("1.5.1.6", "1.5.1.5" if fault == "stale" else "1.5.1.7")
    elif fault == "malformed":
        text = text.replace("/v1.5.1.6/spaCR-1.5.1.6-", "/v1.5.1.6/spaCR-1.5.1.5-", 1)
    elif fault == "duplicate":
        suffix = "Linux-x86_64-Online.run"
        match = helper._installer_url_pattern(suffix).search(text)
        text = text.replace(helper.README_END, match.group(0) + "\n" + helper.README_END)
    else:
        text = text.replace("https://github.com/EinarOlafsson/spacr/releases/download/",
                            "https://github.com/other/spacr/releases/download/", 1)
    path.write_text(text, encoding="utf-8")
    errors = helper.audit_installer_sources(root, releases, site_html=html)
    assert errors
    assert all(str(path) in error for error in errors)


@pytest.mark.parametrize("destination", ["archive", "site"])
def test_prepublication_sources_do_not_excuse_missing_published_assets(
        prepared_installer_source, destination):
    helper, root, releases, html = prepared_installer_source
    url = releases[0]["assets"][0]["browser_download_url"]
    if destination == "archive":
        path = root / helper.INSTALLER_INDEX_PATH
        path.write_text(path.read_text(encoding="utf-8").replace(url, url.replace("1.5.1.5", "1.5.1.4")), encoding="utf-8")
    else:
        html = html.replace(url, url.replace("v1.5.1.5/", "v1.5.1.4/"))
    errors = helper.audit_installer_sources(root, releases, site_html=html)
    assert any("Missing published installer: " + url in error for error in errors)
    assert all((str(root / helper.INSTALLER_INDEX_PATH) if destination == "archive"
                else "Public website:") in error for error in errors)


@pytest.mark.parametrize("candidate", ["1.5.1.5", "1.5.1.4"])
def test_nonfuture_sources_keep_the_strict_published_readme_requirement(
        prepared_installer_source, candidate):
    helper, root, releases, html = prepared_installer_source
    (root / "setup.py").write_text(f'VERSION = "{candidate}"\n', encoding="utf-8")
    assert helper.audit_installer_sources(root, releases, site_html=html) == (
        helper.audit_installer_publication(root, releases, site_html=html))
    assert len(helper.audit_installer_sources(root, releases, site_html=html)) == 60
    helper.sync_published_installer_links(root, releases)
    assert helper.audit_installer_sources(root, releases, site_html=html) == []


@pytest.mark.parametrize("phase", ["published", "prepared"])
def test_archive_current_accepts_only_the_two_coherent_release_phases(
        prepared_installer_source, monkeypatch, phase):
    helper, root, releases, _html = prepared_installer_source
    monkeypatch.setitem(globals(), "ROOT", root)
    monkeypatch.setitem(globals(), "_release_helper", lambda: helper)
    monkeypatch.setitem(globals(), "PAGE", root / helper.INSTALLER_INDEX_PATH)
    if phase == "published":
        (root / "setup.py").write_text('VERSION = "1.5.1.5"\n')
        helper.sync_published_installer_links(root, releases)
    test_the_committed_page_marks_the_version_the_readme_advertises()


@pytest.mark.parametrize("defect", ["stale", "malformed", "duplicate", "marker"])
def test_archive_current_rejects_incoherent_prepared_sources(
        prepared_installer_source, monkeypatch, defect):
    helper, root, _releases, _html = prepared_installer_source
    monkeypatch.setitem(globals(), "ROOT", root)
    monkeypatch.setitem(globals(), "_release_helper", lambda: helper)
    page = root / helper.INSTALLER_INDEX_PATH
    monkeypatch.setitem(globals(), "PAGE", page)
    path = page if defect == "marker" else root / "README.rst"
    text = path.read_text(encoding="utf-8")
    if defect == "stale":
        text = text.replace("1.5.1.6", "1.5.1.4")
    elif defect == "malformed":
        text = text.replace("/v1.5.1.6/", "/v1.5.1.5/", 1)
    elif defect == "duplicate":
        match = helper._installer_url_pattern("Linux-x86_64-Online.run").search(text)
        text = text.replace(helper.README_END, match.group(0) + "\n" + helper.README_END)
    else:
        text = text.replace("1.5.1.5 (current)", "1.5.1.5")
    path.write_text(text, encoding="utf-8")
    with pytest.raises((AssertionError, ValueError)):
        test_the_committed_page_marks_the_version_the_readme_advertises()
