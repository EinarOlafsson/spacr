#!/usr/bin/env python3
"""Small release helper used locally and by GitHub Actions.

The native builders remain platform-specific. This helper owns the release
metadata that must stay identical and collects native online installers into
the repository while updating the README download links in every supported
documentation language.
"""

from __future__ import annotations

import sys
import argparse
import hashlib
import re
import shutil
from datetime import date
from pathlib import Path

from packaging.version import InvalidVersion, Version

VERSION_PATTERN = re.compile(
    r'^(VERSION\s*=\s*)(["\'])([^"\']+)(["\'])$', re.MULTILINE)
PACKAGE_VERSION_PATTERN = re.compile(
    r'^(__version__\s*=\s*)(["\'])([^"\']+)(["\'])$', re.MULTILINE)
PROJECT_RELEASE_PATTERN = re.compile(r"^\d+\.\d+\.\d+(?:\.\d+)?$")
README_BEGIN = ".. spacr-installer-links-begin"
README_END = ".. spacr-installer-links-end"
PLATFORMS = (
    ("Windows 10/11", "Windows-Online-Setup.exe"),
    ("macOS 11+ (Intel and Apple silicon)", "macOS-Universal-Online.pkg"),
    ("64-bit Linux", "Linux-x86_64-Online.run"),
)
#: Offline (air-gapped) bundles, by the platform key the bundle builder takes.
#: Built on request by packaging/offline/build_offline_bundle.py and never
#: linked from the README: the online installers stay the default download.
OFFLINE_PLATFORMS = {
    "linux-x86_64": "Linux-x86_64",
    "windows-x86_64": "Windows-x86_64",
    "macos-arm64": "macOS-arm64",
}
RELEASE_DOWNLOAD_ROOT = "https://github.com/EinarOlafsson/spacr/releases/download"
LOCALIZED_README_CODES = (
    "sv", "de", "es", "zh_CN", "pt", "hi", "ko", "is", "fr",
)
#: The README shows one drawn platform icon per download instead of a text
#: link. The artwork is committed and served from this repository -- a README
#: icon hotlinked from a CDN dies the day that host moves and leaks a request
#: to a third party for every reader of the page.
README_ICON_ROOT = (
    "https://raw.githubusercontent.com/EinarOlafsson/spacr/nightly"
    "/spacr/resources/icons/platforms"
)
README_ICON_WIDTH = 64
#: ``(substitution key, artwork stem, alt-text platform)``, in ``PLATFORMS`` order
README_ICONS = (
    ("Windows", "windows", "Windows 10/11"),
    ("MacOS", "macos", "macOS 11+ (Intel and Apple silicon)"),
    ("Linux", "linux", "64-bit Linux"),
)
README_ICON_ORDER = ("Linux", "MacOS", "Windows")

#: Where the generated download archive is written. It is a page of the
#: published Sphinx site (``docs/source`` -> ``docs/_build/html`` ->
#: einarolafsson.github.io/spacr), NOT of the built copy checked in beside it:
#: writing into ``docs/`` directly is a change the next docs build deletes.
INSTALLER_INDEX_PATH = Path("docs/source/installers.rst")
#: Column order on that page, as requested: version, then Linux, macOS,
#: Windows. The icons are the same artwork the README's download row uses --
#: one glyph set, one place it is drawn.
INSTALLER_INDEX_COLUMNS = ("Linux", "MacOS", "Windows")
INSTALLER_INDEX_ICON_WIDTH = 32
#: GitHub's release list for this project. Public, so no token is required,
#: but one is used when the environment offers it because the anonymous rate
#: limit is 60 requests an hour per address and CI shares its address.
GITHUB_RELEASES_API = (
    "https://api.github.com/repos/EinarOlafsson/spacr/releases?per_page=100")


def read_version(setup_path: Path) -> str:
    match = VERSION_PATTERN.search(setup_path.read_text(encoding="utf-8"))
    if not match:
        raise ValueError(f"Could not find VERSION in {setup_path}")
    return match.group(3)


def collect_frozen_installers(
    source: Path, destination: Path, version: str, source_commit: str,
) -> list[Path]:
    """Select checksummed native payloads built from the exact release commit.

    Native smoke jobs gate this command in the release workflow. Build logs,
    portable archives and standalone helper executables remain CI artifacts;
    Native installers and the mandatory-phase Windows update payload are
    copied into the public asset folder.
    """
    if not PROJECT_RELEASE_PATTERN.fullmatch(version):
        raise ValueError("A numeric release version is required")
    if not re.fullmatch(r"[0-9a-f]{40}", source_commit):
        raise ValueError("An immutable release source commit is required")
    expected = [
        ("windows", f"spaCR-{version}-setup.exe"),
        ("windows", f"spaCR-{version}-update.exe"),
        ("macos", f"spaCR-{version}.dmg"),
        ("debian", f"spacr_{version}_amd64.deb"),
    ]
    selected = []
    for platform, filename in expected:
        root = source / f"legacy-build-{platform}"
        metadata = root / "acceptance"
        for name, value in (("source-commit.txt", source_commit), ("version.txt", version)):
            path = metadata / name
            if path.is_symlink() or not path.is_file() or path.read_text().strip() != value:
                raise ValueError(f"Native {platform} {name} does not match the release")
        allowed = {name for owner, name in expected if owner == platform}
        if platform == "windows":
            allowed.update({f"spaCR-{version}-windows.zip", "spacr-update-helper.exe"})
        elif platform == "macos":
            allowed.add("spacr-update-helper")
        dist = root / "dist"
        if root.is_symlink() or metadata.is_symlink() or dist.is_symlink():
            raise ValueError("Native build directories must not be symbolic links")
        if {path.name for path in dist.iterdir()} - allowed:
            raise ValueError(f"Unexpected native {platform} payload or version")
        payload = dist / filename
        if payload.is_symlink() or not payload.is_file() or payload.stat().st_size == 0:
            raise ValueError(f"Missing regular native {platform} installer")
        manifest = metadata / "SHA256SUMS"
        if manifest.is_symlink() or not manifest.is_file():
            raise ValueError(f"Missing native {platform} checksums")
        checksums = {}
        for line in manifest.read_text().splitlines():
            match = re.fullmatch(r"([0-9a-f]{64})  (.+)", line)
            if match is None or match[2] in checksums:
                raise ValueError(f"Invalid native {platform} checksum manifest")
            checksums[match[2]] = match[1]
        key = f"dist/{filename}" if platform == "debian" else filename
        digest = hashlib.sha256()
        with payload.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if checksums.get(key) != digest.hexdigest():
            raise ValueError(f"Native {platform} installer checksum mismatch")
        target = destination / filename
        if target.exists() or target.is_symlink():
            raise ValueError(f"Native release destination already exists: {filename}")
        selected.append((payload, target, digest.hexdigest()))
    destination.mkdir(parents=True, exist_ok=True)
    for payload, target, expected_digest in selected:
        digest = hashlib.sha256()
        with payload.open("rb") as incoming, target.open("xb") as outgoing:
            for block in iter(lambda: incoming.read(1024 * 1024), b""):
                outgoing.write(block)
                digest.update(block)
        if digest.hexdigest() != expected_digest:
            raise ValueError(f"Native installer changed during collection: {payload.name}")
    return [target for _payload, target, _digest in selected]


def read_package_version(package_version_path: Path) -> str:
    """Return the lightweight version literal used by ``import spacr``."""
    match = PACKAGE_VERSION_PATTERN.search(
        package_version_path.read_text(encoding="utf-8")
    )
    if not match:
        raise ValueError(
            f"Could not find __version__ in {package_version_path}"
        )
    return match.group(3)


def _updated_package_version_text(
    package_version_path: Path,
    requested: str,
) -> tuple[str, str]:
    """Return ``(current, updated text)`` for the lightweight literal."""
    text = package_version_path.read_text(encoding="utf-8")
    match = PACKAGE_VERSION_PATTERN.search(text)
    if not match:
        raise ValueError(
            f"Could not find __version__ in {package_version_path}"
        )
    current = match.group(3)
    replacement = f'{match.group(1)}"{requested}"'
    updated = text[:match.start()] + replacement + text[match.end():]
    return current, updated


def _bumped_version_text(
    setup_path: Path,
    requested: str,
    *,
    allow_current: bool = False,
) -> tuple[str, str, str]:
    """Return ``(new, current, updated setup.py text)`` after validation."""
    try:
        new = Version(requested)
    except InvalidVersion as exc:
        raise ValueError(f"{requested!r} is not a valid Python package version") from exc
    if PROJECT_RELEASE_PATTERN.fullmatch(str(new)) is None:
        raise ValueError(
            f"Release version {requested!r} must have three or four numeric "
            "components"
        )
    current_text = setup_path.read_text(encoding="utf-8")
    match = VERSION_PATTERN.search(current_text)
    if not match:
        raise ValueError(f"Could not find VERSION in {setup_path}")
    current = Version(match.group(3))
    if new == current and allow_current:
        return str(current), str(current), current_text
    if new <= current:
        raise ValueError(
            f"New version {new} must be greater than current version {current}")
    replacement = f'{match.group(1)}"{new}"'
    updated = current_text[:match.start()] + replacement + current_text[match.end():]
    return str(new), str(current), updated


def bump_version(
    setup_path: Path,
    requested: str,
    *,
    allow_current: bool = False,
) -> str:
    new, _current, updated = _bumped_version_text(
        setup_path, requested, allow_current=allow_current)
    setup_path.write_text(updated, encoding="utf-8")
    return new


def _citation_field(text: str, field: str, citation_path: Path) -> re.Match[str]:
    """Find one quoted top-level CFF field and fail on ambiguous metadata."""
    pattern = re.compile(
        rf'^(?P<prefix>{re.escape(field)}\s*:\s*)'
        r'(?P<quote>["\'])(?P<value>[^"\']+)(?P=quote)(?P<suffix>[ \t]*)$',
        re.MULTILINE,
    )
    matches = list(pattern.finditer(text))
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one quoted {field} field in {citation_path}, "
            f"found {len(matches)}"
        )
    return matches[0]


def _replace_citation_field(
    text: str,
    field: str,
    value: str,
    citation_path: Path,
) -> str:
    match = _citation_field(text, field, citation_path)
    return text[:match.start("value")] + value + text[match.end("value"):]


def read_citation_metadata(citation_path: Path) -> tuple[str, str]:
    """Return and validate the version and release date in ``CITATION.cff``."""
    text = citation_path.read_text(encoding="utf-8")
    version = _citation_field(text, "version", citation_path).group("value")
    released = _citation_field(
        text, "date-released", citation_path).group("value")
    try:
        Version(version)
    except InvalidVersion as exc:
        raise ValueError(
            f"CITATION version {version!r} is not a valid Python package version"
        ) from exc
    try:
        parsed_date = date.fromisoformat(released)
    except ValueError as exc:
        raise ValueError(
            f"CITATION date-released {released!r} is not an ISO date"
        ) from exc
    if parsed_date.isoformat() != released:
        raise ValueError(
            f"CITATION date-released {released!r} must use YYYY-MM-DD"
        )
    return version, released


def verify_release_metadata(
    setup_path: Path,
    citation_path: Path,
    *,
    package_version_path: Path | None = None,
) -> str:
    """Require every release-version source to describe the same release."""
    version = read_version(setup_path)
    citation_version, _released = read_citation_metadata(citation_path)
    try:
        parsed_version = Version(version)
    except InvalidVersion as exc:
        raise ValueError(
            f"Release version {version!r} is not a valid Python package version"
        ) from exc
    if PROJECT_RELEASE_PATTERN.fullmatch(str(parsed_version)) is None:
        raise ValueError(
            f"Release version {version!r} must have three or four numeric "
            "components"
        )
    if citation_version != version:
        raise ValueError(
            f"{setup_path} declares {version}, but {citation_path} declares "
            f"{citation_version}"
        )
    if package_version_path is not None:
        package_version = read_package_version(package_version_path)
        if package_version != version:
            raise ValueError(
                f"{setup_path} declares {version}, but "
                f"{package_version_path} declares {package_version}"
            )
    return version


def require_main_merged(root: Path, *, remote: str = "origin", fetch: bool = True) -> str:
    """Refuse a version bump while ``main`` holds commits the checkout lacks.

    A release run commits its notes, the DOI and the installers to ``main``.
    A nightly without them cannot be pushed to ``main``, which showed for
    1.6.0.6 only after the version had been raised (2026-12-29).

    :param root: the repository root.
    :param remote: the remote whose ``main`` is asked.
    :param fetch: ask the remote first; without a network the last known
        ``main`` counts.
    :returns: what was found, for the log.
    :raises ValueError: naming the commits that are missing and the remedy.
    """
    import subprocess

    def git(*arguments):
        """One git command in ``root``."""
        return subprocess.run(["git", *arguments], cwd=str(root), capture_output=True, text=True)

    if git("rev-parse", "--git-dir").returncode:
        return "no git checkout: main not compared"
    branch = f"{remote}/main"
    stale = fetch and git("fetch", "--quiet", remote,
                          f"+refs/heads/main:refs/remotes/{branch}").returncode != 0
    if git("rev-parse", "--verify", "--quiet", branch).returncode:
        return f"{branch} is not known here: main not compared"
    contained = git("merge-base", "--is-ancestor", branch, "HEAD").returncode
    if contained == 0:
        return f"{branch} is merged" + (" (last known state, no network)" if stale else "")
    missing = git("log", "--format=%h %s", f"HEAD..{branch}")
    if contained != 1 or missing.returncode:
        return f"{branch} cannot be compared in this checkout"
    raise ValueError(
        f"{branch} holds commits that this checkout does not have, so the release could not be "
        f"pushed to main. Merge it first: git merge {branch}\n" + missing.stdout.rstrip())


def bump_release(
    setup_path: Path,
    citation_path: Path,
    requested: str,
    *,
    package_version_path: Path | None = None,
    release_date: str | None = None,
    allow_current: bool = False,
) -> str:
    """Validate all files, then bump package and citation metadata together.

    An idempotent rerun preserves the date already recorded for the requested
    release. If a previous helper updated only ``setup.py``, ``allow_current``
    repairs older citation or facade metadata using today's date. All metadata
    checks run before any file is written; the filesystem writes remain
    sequential rather than a cross-file transaction.
    """
    new, current, updated_setup = _bumped_version_text(
        setup_path, requested, allow_current=allow_current)
    citation_text = citation_path.read_text(encoding="utf-8")
    citation_version, _citation_date = read_citation_metadata(citation_path)
    parsed_citation = Version(citation_version)
    parsed_current = Version(current)
    parsed_new = Version(new)

    package_version = current
    updated_package = None
    if package_version_path is not None:
        package_version, updated_package = _updated_package_version_text(
            package_version_path,
            new,
        )
        try:
            parsed_package = Version(package_version)
        except InvalidVersion as exc:
            raise ValueError(
                f"Package version {package_version!r} in "
                f"{package_version_path} is not valid"
            ) from exc
        if parsed_new > parsed_current and parsed_package != parsed_current:
            raise ValueError(
                f"Cannot bump {setup_path} from {current}: "
                f"{package_version_path} declares {package_version}"
            )
        if parsed_new == parsed_current and parsed_package > parsed_new:
            raise ValueError(
                f"Cannot repair {package_version_path}: its version "
                f"{package_version} is newer than {setup_path} version "
                f"{current}"
            )

    if parsed_new > parsed_current and parsed_citation != parsed_current:
        raise ValueError(
            f"Cannot bump {setup_path} from {current}: {citation_path} "
            f"declares {citation_version}"
        )
    if parsed_new == parsed_current and parsed_citation > parsed_new:
        raise ValueError(
            f"Cannot repair {citation_path}: its version {citation_version} "
            f"is newer than {setup_path} version {current}"
        )

    if parsed_citation != parsed_new or citation_version != new:
        released = release_date or date.today().isoformat()
        try:
            parsed_date = date.fromisoformat(released)
        except ValueError as exc:
            raise ValueError(
                f"Release date {released!r} is not an ISO date"
            ) from exc
        if parsed_date.isoformat() != released:
            raise ValueError(
                f"Release date {released!r} must use YYYY-MM-DD"
            )
        citation_text = _replace_citation_field(
            citation_text, "version", new, citation_path)
        citation_text = _replace_citation_field(
            citation_text, "date-released", released, citation_path)
        # The tag is cut from this file, and Zenodo mints the new version
        # DOI only after that release exists. Leaving the previous DOI here
        # tagged v1.5.1.4 as "this release, spaCR 1.5.1.3"; the concept DOI
        # is correct for every version until sync-release-metadata records
        # the minted one.
        if CITATION_VERSION_DOI_ENTRY.search(citation_text):
            citation_text = _citation_version_doi(
                citation_text, new, ZENODO_CONCEPT_DOI,
                CITATION_PENDING_DOI_DESCRIPTION, citation_path)
        elif re.search(r'^doi:', citation_text, re.MULTILINE):
            citation_text = _replace_citation_field(
                citation_text, "doi", ZENODO_CONCEPT_DOI, citation_path)

    readme = setup_path.parent / "README.rst"
    readme_updates = {}
    if readme.is_file():
        readme_updates = {
            path: _updated_readme_text(path, new)
            for path in (readme, *_localized_readmes(readme, None))
        }

    if (allow_current and new == current == package_version == citation_version
            and package_version_path is not None and readme_updates
            and _prepared_release_is_current(setup_path.parent, new, readme_updates)):
        return verify_release_metadata(
            setup_path, citation_path, package_version_path=package_version_path)

    setup_path.write_text(updated_setup, encoding="utf-8")
    citation_path.write_text(citation_text, encoding="utf-8")
    if package_version_path is not None:
        package_version_path.write_text(updated_package, encoding="utf-8")
    # Rewrite versioned sources before their generated images. A tree without
    # the README (a test fixture, an sdist) has no pages to update.
    for path, text in readme_updates.items():
        path.write_text(text, encoding="utf-8")
    if readme.is_file():
        sync_docker_tags(setup_path.parent, new)
    for step in BUMP_ARTEFACT_STEPS:
        step(setup_path.parent, new)
    return verify_release_metadata(
        setup_path,
        citation_path,
        package_version_path=package_version_path,
    )


#: The published container image. Its version tag appears on these pages
#: besides the English and nine translated READMEs; a bump and
#: ``sync-published`` rewrite all of them, so no page advertises an image a
#: release left behind. Only the version changes: ``-cuda12.4`` and ``-cpu``
#: suffixes are kept.
DOCKER_IMAGE = "ghcr.io/einarolafsson/spacr"
DOCKER_TAG_PAGES = (
    Path("docs") / "source" / "installer_guide.rst",
    Path("packaging") / "apptainer" / "README.md",
)
DOCKER_TAG_PATTERN = re.compile(
    rf"(?<![\w.-]){re.escape(DOCKER_IMAGE)}:(\d+(?:\.\d+)+)(?![\w.])")


def docker_tag_pages(root: Path) -> tuple[Path, ...]:
    """Return every page that names a versioned :data:`DOCKER_IMAGE` tag.

    The READMEs' sources come too: the README's Docker commands are code
    blocks that ``tools/build_readme_images.py`` copies from
    ``packaging/readme_source.yaml`` and ``docs/i18n/readme/source``, so a
    tag moved in the README alone would be put back by the next build.
    """
    readme = root / "README.rst"
    sources = (root / "packaging" / "readme_source.yaml",
               *(root / "docs" / "i18n" / "readme" / "source" / f"{code}.yaml"
                 for code in LOCALIZED_README_CODES))
    return (readme, *_localized_readmes(readme, None),
            *(path for path in sources if path.is_file()),
            *(root / page for page in DOCKER_TAG_PAGES))


def docker_tag_versions(text: str) -> set[str]:
    """Return the image versions ``text`` advertises."""
    return {match.group(1) for match in DOCKER_TAG_PATTERN.finditer(text)}


def _prepared_release_is_current(
    root: Path, version: str, readme_updates: dict[Path, str],
) -> bool:
    """Check a prebuilt release before a same-version resume writes anything.

    Metadata equality alone does not establish freshness: the ten installer
    projections, Docker sources, deck and ordinary README check must agree.
    A stale or incomplete tree keeps the normal preparation path.
    """
    import json
    import subprocess

    if any(path.read_text(encoding="utf-8") != text
           for path, text in readme_updates.items()):
        return False
    deck = root / "docs" / "source" / "_static" / "deck" / "slides.json"
    try:
        shown = json.loads(deck.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(shown, dict) or shown.get("version") != version:
        return False
    try:
        for path in docker_tag_pages(root):
            text = path.read_text(encoding="utf-8")
            if (not docker_tag_versions(text)
                    or DOCKER_TAG_PATTERN.sub(
                        lambda match: f"{DOCKER_IMAGE}:{version}", text) != text):
                return False
    except OSError:
        return False
    tool = root / "tools" / "build_readme_images.py"
    if not tool.is_file():
        return False
    result = subprocess.run(
        [sys.executable, str(tool), "--check"], cwd=str(root),
        capture_output=True, text=True)
    return result.returncode == 0


def sync_docker_tags(root: Path, version: str) -> list[Path]:
    """Point every Docker command and tag on the release pages at ``version``.

    Every page is checked before any is written: a page that names no tag
    means its wording moved away from the pattern, which would otherwise
    leave it advertising an old image without anyone noticing.

    :param root: the repository root.
    :param version: the release whose images the pages should name.
    :returns: the pages that changed.
    """
    Version(version)
    updates = {}
    for path in docker_tag_pages(root):
        text = path.read_text(encoding="utf-8")
        if not docker_tag_versions(text):
            raise ValueError(f"{path} names no {DOCKER_IMAGE} version tag")
        updated = DOCKER_TAG_PATTERN.sub(
            lambda match: f"{DOCKER_IMAGE}:{version}", text)
        if updated != text:
            updates[path] = updated
    for path, text in updates.items():
        path.write_text(text, encoding="utf-8")
    return list(updates)


def restamp_info_deck(root: Path, version: str) -> str | None:
    """Redraw the README info deck's title slide for ``version``.

    The title slide reads ``spaCR <version> · github.com/...``; the deck is
    rendered once from its .pptx, which lives outside the repository, so the
    version line is drawn onto the kept picture instead
    (``tools/build_readme_deck.py``). Nothing happens in a tree without the
    deck, when the deck already shows ``version`` (a rerun, or CI's own bump
    step after the maintainer bumped), or where Pillow is not installed.
    Local callers retain that optional-render fallback; release preparation
    installs the renderer dependencies and checks its generated outputs.

    :param root: the repository root.
    :param version: the release being bumped to.
    :returns: the line drawn, or None.
    """
    import importlib.util

    import json

    tool = root / "tools" / "build_readme_deck.py"
    deck = root / "docs" / "source" / "_static" / "deck"
    if not tool.is_file() or not (deck / "slides.json").is_file():
        return None
    try:
        shown = json.loads((deck / "slides.json").read_text(
            encoding="utf-8")).get("version")
    except (OSError, ValueError):
        shown = None
    if shown == version:
        return None
    try:
        import PIL
    except ImportError:
        print(f"info deck: Pillow is not installed here, so its title slide "
              f"still reads {shown}; run python tools/build_readme_deck.py "
              f"--stamp where it is.", file=sys.stderr)
        return None
    del PIL
    spec = importlib.util.spec_from_file_location("build_readme_deck", tool)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.stamp_title(deck, version)


#: Modules ``tools/build_readme_images.py`` needs to draw; ``--check`` needs
#: none of them.
README_IMAGE_MODULES = ("fontTools", "brotli", "uharfbuzz", "yaml")


def rebuild_readme_images(root: Path, version: str) -> bool:
    """Redraw the README's images after :func:`restamp_info_deck`.

    The README's cover is drawn from the deck's title slide, so a bump that
    restamped the slide and left the README alone shipped a cover with the
    old version, which the release CI's README check then refused. Like the
    deck, a tree without the tool or the README is left alone, and a
    missing drawing module, or a failed build, is reported rather than
    allowed to stop the release.

    :param root: the repository root.
    :param version: the release being bumped to; unused, kept for the step
        signature.
    :returns: whether the images were rebuilt.
    """
    import importlib.util
    import subprocess

    del version
    tool = root / "tools" / "build_readme_images.py"
    if not tool.is_file() or not (root / "README.rst").is_file():
        return False
    missing = [name for name in README_IMAGE_MODULES
               if importlib.util.find_spec(name) is None]
    if missing:
        print(f"README images: {', '.join(missing)} not installed here; run "
              f"python tools/build_readme_images.py where they are.",
              file=sys.stderr)
        return False
    result = subprocess.run([sys.executable, str(tool), "--refresh-generated"], cwd=str(root),
                            capture_output=True, text=True)
    if result.returncode:
        print(f"README images: tools/build_readme_images.py failed "
              f"({result.returncode}); run it by hand.\n{result.stderr[-2000:]}",
              file=sys.stderr)
        return False
    return True


#: What :func:`bump_release` regenerates after writing the new version, in
#: order: the deck's title slide, then the README images drawn from it.
BUMP_ARTEFACT_STEPS = (restamp_info_deck, rebuild_readme_images)


def offline_bundle_name(version: str, platform: str, torch_backend: str) -> str:
    """Folder (and ``.tar``) name of one offline bundle.

    The PyTorch wheel line is part of the name because an offline machine
    cannot switch it after the fact: a CPU bundle and a CUDA 12.6 bundle of
    the same release are different downloads.
    """
    if platform not in OFFLINE_PLATFORMS:
        raise ValueError(f"unknown offline platform {platform!r}")
    if not re.fullmatch(r"[a-z0-9]+", torch_backend):
        raise ValueError(f"invalid PyTorch backend {torch_backend!r}")
    return f"spaCR-{version}-{OFFLINE_PLATFORMS[platform]}-Offline-{torch_backend}"


def _installer_paths(source: Path, version: str) -> list[tuple[str, Path]]:
    found = []
    for label, suffix in PLATFORMS:
        name = f"spaCR-{version}-{suffix}"
        matches = [
            path for path in source.rglob("*")
            if path.is_file() and path.name.lower() == name.lower()
        ]
        if len(matches) != 1:
            raise ValueError(
                f"Expected exactly one {name} below {source}, found {len(matches)}")
        found.append((label, matches[0]))
    return found


def _installer_url_pattern(suffix: str) -> re.Pattern[str]:
    """Match one release-asset URL wherever it sits in the README block.

    The download link used to be the target of an inline ``\\`text <url>\\`_``
    reference and is now the ``:target:`` of an image directive, so the URL is
    no longer wrapped in angle brackets and no longer shares a line with its
    label. Matching the URL itself rather than the syntax around it keeps a
    translated README that has not been converted yet working unchanged.

    The stem is matched case-insensitively. The builders name their output
    ``spaCR-<version>-...`` but the assets published under the current tag
    carry a capital S, and GitHub's release download endpoint serves either
    spelling; a case-sensitive match here silently failed every ``collect``.
    """
    return re.compile(
        rf"{re.escape(RELEASE_DOWNLOAD_ROOT)}/v(?P<tag_version>[^/\s<>]+)/"
        rf"spaCR-(?P<file_version>[^/\s<>]+)-{re.escape(suffix)}\b",
        re.IGNORECASE,
    )


def _readme_links(version: str, branch: str) -> str:
    # ``branch`` remains part of the public helper API for compatibility with
    # older local release commands. Published README links intentionally use
    # immutable GitHub release assets rather than mutable branch contents.
    del branch
    references = " ".join(
        f"|Installer{key}|" for key in README_ICON_ORDER)
    lines = [README_BEGIN, "", references, ""]
    for (key, platform, alt), (label, suffix) in zip(README_ICONS, PLATFORMS):
        name = f"spaCR-{version}-{suffix}"
        url = f"{RELEASE_DOWNLOAD_ROOT}/v{version}/{name}"
        lines.extend([
            f".. |Installer{key}| image:: {README_ICON_ROOT}/{platform}.png",
            f"   :width: {README_ICON_WIDTH}",
            f"   :alt: Download spaCR {version} for {alt or label}",
            f"   :target: {url}",
        ])
    lines.extend(["", README_END])
    return "\n".join(lines)


def _replace_readme_block(readme: Path, replacement: str) -> None:
    text = readme.read_text(encoding="utf-8")
    start = text.find(README_BEGIN)
    end = text.find(README_END)
    if start < 0 or end < start:
        raise ValueError(
            f"{readme} must contain {README_BEGIN!r} and {README_END!r}")
    end += len(README_END)
    readme.write_text(text[:start] + replacement + text[end:],
                      encoding="utf-8")


def _localized_readmes(readme: Path, directory: Path | None) -> tuple[Path, ...]:
    """Return the exact translated README set belonging to ``readme``.

    A release is only coherent when every language advertises the same
    immutable assets.  Missing translations therefore fail collection instead
    of quietly leaving stale download links behind.
    """
    locale_dir = directory or readme.parent / "docs" / "i18n" / "readme"
    paths = tuple(
        locale_dir / f"README.{code}.rst" for code in LOCALIZED_README_CODES
    )
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "missing localized README files: " + ", ".join(missing)
        )
    return paths


def _updated_readme_text(readme: Path, version: str) -> str:
    """Update installer versions and URLs without replacing translated prose."""
    text = readme.read_text(encoding="utf-8")
    start = text.find(README_BEGIN)
    end = text.find(README_END)
    if start < 0 or end < start:
        raise ValueError(
            f"{readme} must contain {README_BEGIN!r} and {README_END!r}"
        )
    block_end = end + len(README_END)
    block = text[start:block_end]

    advertised = set()
    for _label, suffix in PLATFORMS:
        matches = list(_installer_url_pattern(suffix).finditer(block))
        if len(matches) != 1:
            raise ValueError(
                f"{readme} must contain exactly one installer link for {suffix}; "
                f"found {len(matches)}"
            )
        match = matches[0]
        if match.group("tag_version") != match.group("file_version"):
            raise ValueError(
                f"{readme} has a malformed installer link for {suffix}"
            )
        advertised.add(match.group("tag_version"))
    if len(advertised) != 1:
        raise ValueError(
            f"{readme} advertises more than one installer version: "
            + ", ".join(sorted(advertised))
        )
    old_version = advertised.pop()

    # The version appears in the URL tag, in the asset file name and in the
    # human-readable label or ``:alt:`` text beside it. Rewriting the whole
    # block leaves every one of them consistent whether the block is still a
    # list of text links or the icon row, and whatever language it is in.
    block = block.replace(old_version, version)

    for _label, suffix in PLATFORMS:
        match = _installer_url_pattern(suffix).search(block)
        if match is None or match.group("tag_version") != version or (
                match.group("file_version") != version):
            raise ValueError(
                f"{readme} could not be updated to installer version {version}"
            )

    return text[:start] + block + text[block_end:]


def installer_index_rows(releases) -> list[tuple[str, dict[str, str]]]:
    """Return ``[(version, {suffix: url})]``, newest release first.

    ``releases`` is GitHub's release list as the API returns it: mappings
    carrying ``tag_name`` and ``assets``.

    A release that shipped no installer at all is left out rather than given a
    row of empty cells -- ``v1.4.9.8``, ``v1.3.6`` and ``v1.3.5`` are real
    releases with real wheels and no native installers, and listing them on a
    page whose whole subject is installers only invites the click that finds
    nothing. A release that shipped SOME of the three keeps its row and gets
    an empty cell for the platform it missed, because that is a fact about
    that release rather than a reason to hide it.

    :param releases: mappings with ``tag_name`` and ``assets``.
    :returns: version + ``{asset suffix: download URL}``, newest first.
    :raises ValueError: when a release carrying installers has a tag that is
        not a version -- silently dropping it would be a missing row on a page
        nobody re-reads.
    """
    rows = {}
    for release in releases:
        if release.get("draft") or release.get("prerelease"):
            continue
        tag = str(release.get("tag_name") or "")
        found = {}
        for asset in release.get("assets") or ():
            name = str(asset.get("name") or "")
            for _label, suffix in PLATFORMS:
                if name.lower().endswith(f"-{suffix}".lower()):
                    found[suffix] = str(
                        asset.get("browser_download_url")
                        or f"{RELEASE_DOWNLOAD_ROOT}/{tag}/{name}")
        if not found:
            continue
        try:
            version = Version(tag.lstrip("vV"))
        except InvalidVersion as exc:
            raise ValueError(
                f"release {tag!r} ships installers but its tag is not a "
                f"version, so it cannot be placed in the archive table"
            ) from exc
        rows.setdefault(version, {}).update(found)
    return [
        (str(version), rows[version])
        for version in sorted(rows, reverse=True)
    ]


def local_installer_release(directory: Path, version: str) -> dict:
    """Describe locally collected installers as the release about to ship.

    The installer workflow runs before GitHub creates the release. Supplying
    this synthetic row lets the committed archive link to the new version on
    the same run instead of staying one release behind.

    :param directory: folder containing the just-built installers.
    :param version: release version represented by those files.
    :returns: a GitHub-release-shaped mapping for
        :func:`installer_index_rows`.
    :raises ValueError: when the folder does not contain exactly one file for
        each supported platform.
    """
    assets = []
    for _label, suffix in PLATFORMS:
        matches = [
            path for path in directory.iterdir()
            if path.is_file()
            and path.name.lower() == f"spacr-{version}-{suffix}".lower()
        ]
        if len(matches) != 1:
            raise ValueError(
                f"Expected exactly one spaCR-{version}-{suffix} in "
                f"{directory}, found {len(matches)}"
            )
        name = matches[0].name
        assets.append({
            "name": name,
            "browser_download_url": (
                f"{RELEASE_DOWNLOAD_ROOT}/v{version}/{name}"
            ),
        })
    return {"tag_name": f"v{version}", "assets": assets}


def render_installer_index(releases, current_version: str) -> str:
    """Render the download archive page.

    Every released installer stays on GitHub -- a new tag cannot touch an old
    tag's assets -- but ``collect`` rewrites the README's three links to the
    version being released, so the moment a new version ships there is no path
    anywhere in the project to the previous one. This page is that path, and
    it is generated rather than maintained: a table of download links typed by
    hand is a table that is wrong one release later.

    :param releases: GitHub's release list; see :func:`installer_index_rows`.
    :param current_version: the version the README currently advertises.
    :returns: the reStructuredText page.
    """
    rows = installer_index_rows(releases)
    suffix_by_key = dict(zip((key for key, _, _ in README_ICONS),
                             (suffix for _label, suffix in PLATFORMS)))
    alt_by_key = {key: alt for key, _stem, alt in README_ICONS}
    stem_by_key = {key: stem for key, stem, _alt in README_ICONS}

    lines = [
        ".. _installer-archive:",
        "",
        "Installer archive",
        "=================",
        "",
        "Choose a platform icon to download that version of spaCR. Releases",
        "are listed newest first, and the current release is marked below.",
        "",
        "These are *online* installers. Each one installs the spaCR version",
        "shown in its row, even when a newer release is available.",
        "",
    ]
    for key in INSTALLER_INDEX_COLUMNS:
        lines.extend([
            f".. |{key}| image:: {README_ICON_ROOT}/{stem_by_key[key]}.png",
            f"   :width: {INSTALLER_INDEX_ICON_WIDTH}",
            f"   :alt: {alt_by_key[key]}",
            "",
        ])
    link_icons = []
    for version, assets in rows:
        for key in INSTALLER_INDEX_COLUMNS:
            url = assets.get(suffix_by_key[key])
            if url is None:
                continue
            substitution = f"{key}-{version.replace('.', '-')}"
            link_icons.append((substitution, key, version, url))
    for substitution, key, version, url in link_icons:
        lines.extend([
            f".. |{substitution}| image:: "
            f"{README_ICON_ROOT}/{stem_by_key[key]}.png",
            f"   :width: {INSTALLER_INDEX_ICON_WIDTH}",
            f"   :alt: Download spaCR {version} for {alt_by_key[key]}",
            f"   :target: {url}",
            "",
        ])
    lines.extend([
        ".. list-table::",
        "   :header-rows: 1",
        "   :widths: 25 25 25 25",
        "",
        "   * - Version",
    ])
    lines.extend(f"     - |{key}|" for key in INSTALLER_INDEX_COLUMNS)
    for version, assets in rows:
        label = version + (" (current)" if version == current_version else "")
        lines.append(f"   * - {label}")
        for key in INSTALLER_INDEX_COLUMNS:
            url = assets.get(suffix_by_key[key])
            if url is None:
                # No installer for that platform in that release. An empty
                # cell, never a link that 404s.
                lines.append("     - ")
            else:
                substitution = f"{key}-{version.replace('.', '-')}"
                lines.append(f"     - |{substitution}|")
    lines.append("")
    return "\n".join(lines)


def fetch_releases(url: str = GITHUB_RELEASES_API):
    """Return GitHub's release list for this project.

    Kept apart from the rendering so the page can be generated from a
    recorded list in a test without reaching the network.

    :param url: the releases endpoint.
    :returns: all pages of published stable releases, newest first as supplied
        by GitHub. Drafts and prereleases are excluded from public downloads.
    """
    import json
    import os
    import urllib.request

    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    releases = []
    seen = set()
    while url:
        if url in seen:
            raise ValueError("GitHub release pagination repeated a page")
        seen.add(url)
        request = urllib.request.Request(
            url, headers={"Accept": "application/vnd.github+json",
                          "User-Agent": "spacr-release-helper"})
        if token:
            request.add_header("Authorization", f"Bearer {token}")
        with urllib.request.urlopen(request, timeout=60) as response:
            page = json.load(response)
            if not isinstance(page, list):
                raise ValueError("GitHub releases response must be a list")
            releases.extend(r for r in page if not r.get("draft") and not r.get("prerelease"))
            next_page = re.search(r'<([^>]+)>;\s*rel="next"', response.headers.get("Link", ""))
            url = next_page.group(1) if next_page else ""
            if url and not url.startswith("https://api.github.com/repos/EinarOlafsson/spacr/releases?"):
                raise ValueError("Unexpected GitHub releases pagination URL")
    return releases


def published_installer_version(releases) -> tuple[str, dict[str, str]]:
    """Latest stable release with an actual installer for every platform.

    A wheel-only release or a partially uploaded installer release cannot
    supply the README's three downloads. The archive still lists partial rows.
    """
    required = {suffix for _label, suffix in PLATFORMS}
    for version, assets in installer_index_rows(releases):
        if required <= assets.keys():
            return version, assets
    raise ValueError("No published stable release has all three installers")


def sync_published_installer_links(root: Path, releases) -> list[Path]:
    """Refresh every README's installer block and the archive from one snapshot.

    Preserve translated prose and use the exact published asset URLs. This
    does not change the package version, download binaries or publish a site.
    All README blocks are validated before any source is written.
    """
    version, assets = published_installer_version(releases)
    readme = root / "README.rst"
    updates = {}
    for path in (readme, *_localized_readmes(readme, None)):
        text = _updated_readme_text(path, version)
        for _label, suffix in PLATFORMS:
            text = _installer_url_pattern(suffix).sub(lambda _match: assets[suffix], text)
        updates[path] = text
    updates[root / INSTALLER_INDEX_PATH] = render_installer_index(releases, version)
    for path, text in updates.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return list(updates)


def installer_publication_errors(text: str, releases, *, archive=False) -> list[str]:
    """Compare source RST or rendered HTML download links with published assets.

    Archive pages must contain every published installer; README download rows
    must match the latest complete release. No guessed filenames or local
    package-version assumptions enter this comparison.
    """
    from html import unescape

    version, latest = published_installer_version(releases)
    expected = ({url for _version, assets in installer_index_rows(releases)
                 for url in assets.values()} if archive else set(latest.values()))
    found = {match.group(0) for _label, suffix in PLATFORMS
             for match in _installer_url_pattern(suffix).finditer(unescape(text))}
    errors = ["Missing published installer: " + url for url in sorted(expected - found)]
    errors += ["Unexpected or stale installer: " + url for url in sorted(found - expected)]
    if archive:
        marked = re.findall(r"\b(\d+(?:\.\d+){2,3})\s+\(current\)", unescape(text))
        if marked != [version]:
            errors.append(f"Archive current marker {marked!r} must be {[version]!r}")
    return errors


def audit_installer_publication(root: Path, releases, *, site_html=None) -> list[str]:
    """Read-only check of local download entry points and optional public HTML."""
    readme = root / "README.rst"
    pages = [(p, False) for p in (readme, *_localized_readmes(readme, None))]
    pages.append((root / INSTALLER_INDEX_PATH, True))
    errors = []
    for path, archive in pages:
        errors.extend(f"{path}: {error}" for error in installer_publication_errors(
            path.read_text(encoding="utf-8"), releases, archive=archive))
    if site_html is not None:
        errors.extend("Public website: " + error for error in installer_publication_errors(
            site_html, releases, archive=True))
    return errors


def audit_installer_sources(root: Path, releases, *, site_html=None) -> list[str]:
    """Check prepared source links separately from already published downloads.

    A newer candidate must advertise its own exact canonical installer URLs.
    Its archive and the public site still describe actual published assets.
    Candidates at or below the published version use the strict publication
    audit, so a historical or stale checkout cannot masquerade as preparation.
    """
    candidate = read_version(root / "setup.py")
    published, _assets = published_installer_version(releases)
    if Version(candidate) <= Version(published):
        return audit_installer_publication(root, releases, site_html=site_html)

    from html import unescape

    def links(text):
        return {match.group(0) for _label, suffix in PLATFORMS
                for match in _installer_url_pattern(suffix).finditer(unescape(text))}

    expected = links(_readme_links(candidate, "main"))
    readme = root / "README.rst"
    errors = []
    for path in (readme, *_localized_readmes(readme, None)):
        text = path.read_text(encoding="utf-8")
        try:
            _updated_readme_text(path, candidate)
        except ValueError as error:
            errors.append(str(error))
        found = links(text)
        errors.extend(f"{path}: Missing prepared installer: {url}"
                      for url in sorted(expected - found))
        errors.extend(f"{path}: Unexpected or stale installer: {url}"
                      for url in sorted(found - expected))
    archive = root / INSTALLER_INDEX_PATH
    errors.extend(f"{archive}: {error}" for error in installer_publication_errors(
        archive.read_text(encoding="utf-8"), releases, archive=True))
    if site_html is not None:
        errors.extend("Public website: " + error for error in installer_publication_errors(
            site_html, releases, archive=True))
    return errors


def write_installer_index(
    destination: Path,
    setup_path: Path,
    releases=None,
    current_installers: Path | None = None,
) -> Path:
    """Write the archive page and return where it went.

    :param destination: the page to write.
    :param setup_path: ``setup.py``, read for the current version.
    :param releases: release list; fetched from GitHub when omitted.
    :param current_installers: optional just-built installer folder to merge
        into the published release history.
    :returns: the written path.
    """
    if releases is None:
        releases = fetch_releases()
    if current_installers is not None:
        releases = [
            *releases,
            local_installer_release(
                current_installers, read_version(setup_path)),
        ]
    destination.parent.mkdir(parents=True, exist_ok=True)
    current_version = (read_version(setup_path) if current_installers is not None
                       else published_installer_version(releases)[0])
    destination.write_text(
        render_installer_index(releases, current_version),
        encoding="utf-8")
    return destination


def collect_installers(
    source: Path,
    destination: Path,
    readme: Path,
    setup_path: Path,
    branch: str,
    localized_readme_dir: Path | None = None,
    release_version: str | None = None,
) -> list[Path]:
    """Copy one version's installers into the repository and relink the READMEs.

    :param source: folder searched recursively for the three installers.
    :param destination: the committed installer folder.
    :param readme: the root README whose download block is rewritten.
    :param setup_path: ``setup.py``, read for the version when
        ``release_version`` is not given.
    :param branch: branch the links are written for.
    :param localized_readme_dir: folder of the translated READMEs.
    :param release_version: the version the installers belong to, for a
        checkout whose own version is ahead of the last published release.
    :returns: the copied installer paths.
    """
    version = release_version or read_version(setup_path)
    installers = _installer_paths(source, version)
    readmes = (readme, *_localized_readmes(readme, localized_readme_dir))
    # Validate every translated block before copying or deleting anything.
    readme_updates = {
        path: _updated_readme_text(path, version) for path in readmes
    }
    destination.mkdir(parents=True, exist_ok=True)

    copied = []
    for _label, path in installers:
        case_match = next(
            (existing for existing in destination.iterdir()
             if existing.is_file()
             and existing.name.lower() == path.name.lower()),
            None,
        )
        target = case_match or destination / path.name
        if path.resolve() != target.resolve():
            shutil.copy2(path, target)
        copied.append(target)

    manifest_rows = []
    for candidate in destination.iterdir():
        if not candidate.is_file():
            continue
        for label, suffix in PLATFORMS:
            match = re.fullmatch(
                rf"spacr-(?P<version>.+)-{re.escape(suffix)}",
                candidate.name,
                flags=re.IGNORECASE,
            )
            if match is None:
                continue
            parsed = Version(match.group("version"))
            digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
            manifest_rows.append((parsed, label, candidate, digest))
            break
    platform_order = {
        label: index
        for index, (label, _suffix) in enumerate(reversed(PLATFORMS))
    }
    manifest_rows.sort(key=lambda row: platform_order[row[1]])
    manifest_rows.sort(key=lambda row: row[0], reverse=True)

    application_readme = [
        "spaCR lightweight installers",
        "============================",
        "",
        f"Current version: ``{version}``",
        "",
        "New releases are added here without removing earlier versions.",
        "These small online installers download a private Python runtime and",
        "dependencies during installation. Every installer pins the spaCR",
        "version in its filename.",
        "",
    ]
    for retained_version, label, path, digest in manifest_rows:
        application_readme.extend([
            f"spaCR {retained_version} — {label}",
            "-" * len(f"spaCR {retained_version} — {label}"),
            "",
            f"* File: ``{path.name}``",
            f"* Size: ``{path.stat().st_size}`` bytes",
            f"* SHA-256: ``{digest}``",
            "",
        ])
    (destination / "README.rst").write_text(
        "\n".join(application_readme), encoding="utf-8")
    # ``branch`` remains accepted for compatibility with old release commands;
    # every README now points to the immutable release tag.
    del branch
    for path, updated in readme_updates.items():
        path.write_text(updated, encoding="utf-8")
    return copied


#: Zenodo's record id for the spaCR *concept*: every GitHub release is archived
#: as a new version under it, and each version gets its own DOI.
ZENODO_CONCEPT_RECORD = "21343316"
ZENODO_CONCEPT_DOI = f"10.5281/zenodo.{ZENODO_CONCEPT_RECORD}"
ZENODO_RECORDS_API = "https://zenodo.org/api/records"
PYPI_RELEASE_API = "https://pypi.org/pypi/spacr/{version}/json"
CONDA_RECIPE_PATH = Path("conda-forge/recipe/recipe.yaml")
#: The CITATION.cff identifier that names one release, e.g.
#: ``description: "Version DOI: this release, spaCR 1.5.1.0. Cite this ..."``.
#: The concept DOI's description names no version, which is what tells the two
#: apart -- the same rule tests/test_packaging_metadata.py applies.
CITATION_VERSION_DOI_ENTRY = re.compile(
    r'^(?P<indent>[ \t]*)- type:[ \t]*doi[ \t]*\n'
    r'(?P=indent)[ \t]+value:[ \t]*"(?P<value>[^"\n]+)"[ \t]*\n'
    r'(?P=indent)[ \t]+description:[ \t]*"'
    r'(?P<before>[^"\n]*?\bspaCR\s+)(?P<named>\d+(?:\.\d+)*)(?P<after>[^"\n]*)"',
    re.MULTILINE,
)
RECIPE_VERSION = re.compile(
    r'^(?P<prefix>[ \t]*version:[ \t]*")(?P<value>[^"\n]+)(?P<suffix>")',
    re.MULTILINE)
RECIPE_SHA256 = re.compile(
    r'^(?P<prefix>[ \t]*sha256:[ \t]*)(?P<value>[0-9A-Fa-f]{64})\b',
    re.MULTILINE)
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
DOI_PATTERN = re.compile(r"^10\.\d{4,9}/\S+$")
#: The version-DOI description once Zenodo has minted it, and while it has not.
#: Both name the release, so CITATION_VERSION_DOI_ENTRY finds either.
CITATION_VERSION_DOI_DESCRIPTION = (
    "Version DOI: this release, spaCR {version}. Cite this to point at the "
    "exact code a result came from.")
CITATION_PENDING_DOI_DESCRIPTION = (
    "Version DOI: pending for spaCR {version}. Zenodo mints it after the "
    "GitHub release; until then this is the concept DOI.")


def citation_doi_is_pending(text: str, citation_path: Path = Path("CITATION.cff")) -> bool:
    """Whether ``CITATION.cff`` still waits for its release's version DOI."""
    entry = _single(CITATION_VERSION_DOI_ENTRY, text,
                    "version-DOI identifier", citation_path)
    return entry.group("before").startswith("Version DOI: pending for ")


def _citation_version_doi(text: str, version: str, doi: str, description: str,
                          citation_path: Path) -> str:
    """Set the top-level ``doi:`` and the version-DOI entry for ``version``."""
    text = _replace_citation_field(text, "doi", doi, citation_path)
    entry = _single(CITATION_VERSION_DOI_ENTRY, text,
                    "version-DOI identifier", citation_path)
    described = description.format(version=version)
    start = entry.start("before")
    return (text[:entry.start("value")] + doi
            + text[entry.end("value"):start] + described
            + text[entry.end("after"):])


class MetadataNotReady(RuntimeError):
    """A release exists but a service has not published what it mints yet."""


def verify_pypi_source(wheel_dir: Path, published, version: str, source_commit: str) -> str:
    """Match PyPI to the validated wheel's immutable source-pinned description.

    Wheel timestamps and archive bytes are deliberately outside this check.
    The package gate already validates the description against the checkout;
    this comparison prevents a resume from adopting another source's upload.
    """
    from email import message_from_string
    import zipfile

    if PROJECT_RELEASE_PATTERN.fullmatch(version) is None:
        raise ValueError("Expected a numeric release version")
    if re.fullmatch(r"[0-9a-f]{40}", source_commit) is None:
        raise ValueError("Expected a full lowercase release source SHA")
    wheels = list(wheel_dir.glob("*.whl"))
    if len(wheels) != 1:
        raise ValueError("Expected exactly one validated release wheel")
    with zipfile.ZipFile(wheels[0]) as wheel:
        names = [name for name in wheel.namelist()
                 if name.endswith(".dist-info/METADATA")]
        if len(names) != 1:
            raise ValueError("Expected exactly one wheel METADATA entry")
        metadata = message_from_string(wheel.read(names[0]).decode("utf-8"))
    if (metadata.get_all("Name") != ["spacr"]
            or metadata.get_all("Version") != [version]
            or metadata.get_all("Description-Content-Type") != ["text/markdown"]):
        raise ValueError("Validated wheel package, version or description type differs")
    description = metadata.get_payload()
    if not isinstance(description, str):
        raise ValueError("Validated wheel has no text description")
    pins = set(re.findall(
        r"https://(?:raw\.githubusercontent\.com/EinarOlafsson/spacr|"
        r"github\.com/EinarOlafsson/spacr/blob)/([0-9a-fA-F]{40})/",
        description))
    if pins != {source_commit}:
        raise ValueError("Validated wheel description lacks the exact release source pin")
    info = published.get("info") if isinstance(published, dict) else None
    if not isinstance(info, dict) or info.get("name") != "spacr" or info.get("version") != version:
        raise ValueError("Published PyPI package or version differs")
    if info.get("description") != description:
        raise ValueError("Published PyPI description differs from the validated source wheel")
    return source_commit


def fetch_json(url: str):
    """GET ``url`` and decode it as JSON (the only network access here)."""
    import json
    import urllib.request

    request = urllib.request.Request(
        url, headers={"Accept": "application/json",
                      "User-Agent": "spacr-release-helper"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def _is_transient(exc: BaseException) -> bool:
    """Network and 404/429/5xx answers are worth waiting out; others are not."""
    import urllib.error

    if isinstance(exc, MetadataNotReady):
        return True
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code in (404, 408, 425, 429) or exc.code >= 500
    return isinstance(exc, (urllib.error.URLError, TimeoutError, OSError))


def _with_retries(lookup, *, attempts: int, delay: float, sleep, label: str):
    """Call ``lookup`` until it answers, waiting ``delay`` s between tries.

    Zenodo mints a version DOI a few minutes after the GitHub release that
    triggers it, so "not there yet" is the expected first answer rather than
    an error.
    """
    import sys

    if attempts < 1:
        raise ValueError("attempts must be at least 1")
    for attempt in range(1, attempts + 1):
        try:
            return lookup()
        except Exception as exc:
            if not _is_transient(exc) or attempt == attempts:
                raise
            print(f"{label}: attempt {attempt}/{attempts}: {exc}; "
                  f"retrying in {delay:g} s", file=sys.stderr)
            sleep(delay)
    raise AssertionError("unreachable")


def zenodo_version_record(
    version: str,
    *,
    fetch=fetch_json,
    concept: str = ZENODO_CONCEPT_RECORD,
) -> dict[str, str]:
    """Return ``{"doi", "released"}`` for spaCR ``version`` on Zenodo.

    Searches every version under the concept record. Zenodo's GitHub
    integration names each version after the release tag (``v1.5.1.0``), so
    both spellings are accepted. Raises :class:`MetadataNotReady` while the
    version has not been archived.
    """
    from urllib.parse import urlencode

    url = f"{ZENODO_RECORDS_API}?" + urlencode({
        "q": f"conceptrecid:{concept}",
        "all_versions": "true",
        "sort": "mostrecent",
        "size": "25",
    })
    payload = fetch(url)
    hits = ((payload or {}).get("hits") or {}).get("hits") or []
    wanted = str(Version(version))
    for hit in hits:
        metadata = hit.get("metadata") or {}
        named = str(metadata.get("version") or "").strip()
        if named[:1] in ("v", "V"):
            named = named[1:]
        try:
            if str(Version(named)) != wanted:
                continue
        except InvalidVersion:
            continue
        if str(hit.get("conceptrecid", concept)) != str(concept):
            continue
        doi = str(hit.get("doi") or metadata.get("doi") or "").strip()
        if not DOI_PATTERN.match(doi):
            raise MetadataNotReady(
                f"Zenodo lists spaCR {version} but has not minted its DOI yet")
        if doi == f"10.5281/zenodo.{concept}":
            raise ValueError(
                f"Zenodo returned the concept DOI {doi} for spaCR {version}; "
                "a version DOI is required")
        released = str(metadata.get("publication_date") or "").strip()
        try:
            released = date.fromisoformat(released[:10]).isoformat()
        except ValueError as exc:
            raise ValueError(
                f"Zenodo publication date {released!r} for spaCR {version} "
                "is not an ISO date") from exc
        return {"doi": doi, "released": released}
    raise MetadataNotReady(
        f"Zenodo has not archived spaCR {version} under concept {concept} yet")


def pypi_sdist_sha256(version: str, *, fetch=fetch_json) -> str:
    """Return the SHA-256 PyPI records for ``spacr-<version>.tar.gz``."""
    payload = fetch(PYPI_RELEASE_API.format(version=version))
    for entry in (payload or {}).get("urls") or []:
        if entry.get("packagetype") != "sdist":
            continue
        digest = str((entry.get("digests") or {}).get("sha256") or "").lower()
        if not SHA256_PATTERN.match(digest):
            raise ValueError(
                f"PyPI's sdist for spaCR {version} carries no valid sha256")
        return digest
    raise MetadataNotReady(f"PyPI has no sdist for spaCR {version} yet")


def lookup_release_metadata(
    version: str,
    *,
    fetch=fetch_json,
    attempts: int = 40,
    delay: float = 30.0,
    sleep=None,
) -> dict[str, str]:
    """Wait for Zenodo's version DOI and PyPI's sdist digest for ``version``."""
    import time

    sleep = time.sleep if sleep is None else sleep
    record = _with_retries(
        lambda: zenodo_version_record(version, fetch=fetch),
        attempts=attempts, delay=delay, sleep=sleep, label="Zenodo")
    sha256 = _with_retries(
        lambda: pypi_sdist_sha256(version, fetch=fetch),
        attempts=attempts, delay=delay, sleep=sleep, label="PyPI")
    return {"version": str(Version(version)), "doi": record["doi"],
            "released": record["released"], "sha256": sha256}


def _single(pattern: re.Pattern[str], text: str, what: str, path: Path):
    matches = list(pattern.finditer(text))
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one {what} in {path}, found {len(matches)}")
    return matches[0]


def _refuse_older(current: str, requested: str, path: Path) -> None:
    try:
        older = Version(requested) < Version(current)
    except InvalidVersion as exc:
        raise ValueError(f"{path} names an invalid version {current!r}") from exc
    if older:
        raise ValueError(
            f"{path} already names spaCR {current}; refusing to move it back "
            f"to {requested}")


def updated_citation_text(
    text: str,
    metadata: dict[str, str],
    citation_path: Path = Path("CITATION.cff"),
) -> str:
    """Point ``CITATION.cff`` at one release: version, date and version DOI."""
    version, doi = metadata["version"], metadata["doi"]
    if not DOI_PATTERN.match(doi) or doi == ZENODO_CONCEPT_DOI:
        raise ValueError(f"{doi!r} is not a version DOI")
    current = _citation_field(text, "version", citation_path).group("value")
    _refuse_older(current, version, citation_path)
    text = _replace_citation_field(text, "version", version, citation_path)
    text = _replace_citation_field(
        text, "date-released", metadata["released"], citation_path)
    return _citation_version_doi(text, version, doi,
                                 CITATION_VERSION_DOI_DESCRIPTION, citation_path)


def updated_recipe_text(
    text: str,
    metadata: dict[str, str],
    recipe_path: Path = CONDA_RECIPE_PATH,
) -> str:
    """Point the reference conda recipe at one release's PyPI sdist."""
    version, sha256 = metadata["version"], metadata["sha256"].lower()
    if not SHA256_PATTERN.match(sha256):
        raise ValueError(f"{sha256!r} is not a SHA-256 digest")
    found = _single(RECIPE_VERSION, text, "quoted version", recipe_path)
    _refuse_older(found.group("value"), version, recipe_path)
    text = text[:found.start("value")] + version + text[found.end("value"):]
    digest = _single(RECIPE_SHA256, text, "sha256", recipe_path)
    return text[:digest.start("value")] + sha256 + text[digest.end("value"):]


def sync_release_metadata(root: Path, metadata: dict[str, str]) -> list[Path]:
    """Write one release's DOI and sdist digest; return the files changed.

    Both files are computed before either is written, so a malformed recipe
    cannot leave a half-updated citation behind. An absent recipe is skipped:
    it is an optional reference mirror.
    """
    citation = root / "CITATION.cff"
    recipe = root / CONDA_RECIPE_PATH
    planned = [(citation, updated_citation_text(
        citation.read_text(encoding="utf-8"), metadata, citation))]
    if recipe.is_file():
        planned.append((recipe, updated_recipe_text(
            recipe.read_text(encoding="utf-8"), metadata, recipe)))
    changed = []
    for path, updated in planned:
        if path.read_text(encoding="utf-8") != updated:
            path.write_text(updated, encoding="utf-8")
            changed.append(path)
    return changed


def main() -> int:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    version_parser = subparsers.add_parser("version")
    version_parser.add_argument("--setup", type=Path, default=Path("setup.py"))

    bump_parser = subparsers.add_parser("bump")
    bump_parser.add_argument("new_version")
    bump_parser.add_argument("--setup", type=Path, default=Path("setup.py"))
    bump_parser.add_argument(
        "--citation", type=Path, default=Path("CITATION.cff"))
    bump_parser.add_argument(
        "--package-version",
        type=Path,
        default=Path("spacr/_version.py"),
        help="facade version literal kept synchronized with release metadata",
    )
    bump_parser.add_argument(
        "--date",
        dest="release_date",
        help="release date in YYYY-MM-DD form (defaults to today)",
    )
    bump_parser.add_argument(
        "--allow-current",
        action="store_true",
        help="treat an already-current requested version as an idempotent rerun",
    )

    verify_parser = subparsers.add_parser(
        "verify", help="verify setup.py and CITATION.cff release metadata")
    verify_parser.add_argument("--setup", type=Path, default=Path("setup.py"))
    verify_parser.add_argument(
        "--citation", type=Path, default=Path("CITATION.cff"))
    verify_parser.add_argument(
        "--package-version",
        type=Path,
        default=Path("spacr/_version.py"),
        help="facade version literal verified against release metadata",
    )

    pypi_parser = subparsers.add_parser(
        "verify-pypi-source", help="verify PyPI matches the exact validated source wheel")
    pypi_parser.add_argument("--wheel-dir", type=Path, required=True)
    pypi_parser.add_argument("--pypi-json", type=Path, required=True)
    pypi_parser.add_argument("--version", required=True)
    pypi_parser.add_argument("--source-commit", required=True)

    collect_parser = subparsers.add_parser("collect")
    collect_parser.add_argument("--source", type=Path, default=Path("dist/online"))
    collect_parser.add_argument(
        "--destination", type=Path, default=Path("spacr/application"))
    collect_parser.add_argument("--readme", type=Path, default=Path("README.rst"))
    collect_parser.add_argument(
        "--localized-readme-dir",
        type=Path,
        help=(
            "directory containing all nine README.<language>.rst files; "
            "defaults to docs/i18n/readme beside the root README"
        ),
    )
    collect_parser.add_argument("--setup", type=Path, default=Path("setup.py"))
    collect_parser.add_argument("--branch", default="main")
    collect_parser.add_argument(
        "--release-version",
        help="version of the installers, instead of the one in --setup")

    subparsers.add_parser(
        "published-version",
        help="print the latest published release that has every installer")

    frozen_parser = subparsers.add_parser("collect-frozen")
    frozen_parser.add_argument("--source", type=Path, required=True)
    frozen_parser.add_argument("--destination", type=Path, required=True)
    frozen_parser.add_argument("--version", dest="release_version", required=True)
    frozen_parser.add_argument("--source-commit", required=True)

    index_parser = subparsers.add_parser(
        "index", help="regenerate the installer archive page from GitHub")
    index_parser.add_argument(
        "--output", type=Path, default=INSTALLER_INDEX_PATH)
    index_parser.add_argument("--setup", type=Path, default=Path("setup.py"))
    index_parser.add_argument(
        "--releases", type=Path,
        help="a recorded GitHub release list, instead of fetching one")
    index_parser.add_argument(
        "--current-installers", type=Path,
        help=("folder containing the just-built release installers; adds the "
              "new row before the GitHub release itself exists"))

    for command in ("sync-published", "audit-published"):
        publication_parser = subparsers.add_parser(
            command, help="synchronize or audit installer links against GitHub releases")
        publication_parser.add_argument("--root", type=Path, default=Path("."))
        publication_parser.add_argument("--releases", type=Path,
                                        help="recorded GitHub release list for offline use")
        if command == "audit-published":
            publication_parser.add_argument("--site", help="also audit this public archive URL")

    metadata_parser = subparsers.add_parser(
        "sync-release-metadata",
        help=("record a published release's Zenodo version DOI and PyPI sdist "
              "sha256 in CITATION.cff and the conda-forge recipe"))
    metadata_parser.add_argument(
        "--version", dest="release_version",
        help="released version (defaults to setup.py's VERSION)")
    metadata_parser.add_argument("--root", type=Path, default=Path("."))
    metadata_parser.add_argument(
        "--metadata", type=Path,
        help="JSON written by --lookup-only; skips the network lookups")
    metadata_parser.add_argument(
        "--lookup-only", action="store_true",
        help="print the looked-up metadata as JSON and change no file")
    metadata_parser.add_argument(
        "--attempts", type=int, default=40,
        help="tries per service before giving up (default 40)")
    metadata_parser.add_argument(
        "--delay", type=float, default=30.0,
        help="seconds between tries (default 30)")

    args = parser.parse_args()
    if args.command == "version":
        print(read_version(args.setup))
    elif args.command == "published-version":
        print(published_installer_version(fetch_releases())[0])
    elif args.command == "collect-frozen":
        for path in collect_frozen_installers(
                args.source, args.destination, args.release_version, args.source_commit):
            print(path)
    elif args.command == "bump":
        # A resumed release raises no version: it is the one on main already, so main is not fetched.
        if not (args.allow_current and args.new_version == read_version(args.setup)):
            found = require_main_merged(args.setup.resolve().parent)
            if not found.endswith("is merged"):
                print(found, file=sys.stderr)
        print(bump_release(
            args.setup,
            args.citation,
            args.new_version,
            package_version_path=args.package_version,
            release_date=args.release_date,
            allow_current=args.allow_current,
        ))
    elif args.command == "verify":
        print(verify_release_metadata(
            args.setup,
            args.citation,
            package_version_path=args.package_version,
        ))
    elif args.command == "verify-pypi-source":
        import json
        print(verify_pypi_source(
            args.wheel_dir, json.loads(args.pypi_json.read_text(encoding="utf-8")),
            args.version, args.source_commit))
    elif args.command == "index":
        import json
        releases = (
            json.loads(args.releases.read_text(encoding="utf-8"))
            if args.releases else None)
        print(write_installer_index(
            args.output, args.setup, releases, args.current_installers))
    elif args.command in ("sync-published", "audit-published"):
        import json
        releases = (json.loads(args.releases.read_text(encoding="utf-8"))
                    if args.releases else fetch_releases())
        if args.command == "sync-published":
            for path in sync_published_installer_links(args.root, releases):
                print(path)
            # The images are built from the same tag as the installers.
            version, _assets = published_installer_version(releases)
            for path in sync_docker_tags(args.root, version):
                print(path)
        else:
            site_html = None
            if args.site:
                import urllib.request
                with urllib.request.urlopen(args.site, timeout=30) as response:
                    site_html = response.read().decode("utf-8")
            errors = audit_installer_publication(args.root, releases, site_html=site_html)
            if errors:
                print("\n".join(errors))
                return 1
            print("Installer publication matches GitHub's published assets.")
    elif args.command == "sync-release-metadata":
        import json
        version = args.release_version or read_version(args.root / "setup.py")
        if args.metadata:
            metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
            if metadata.get("version") != str(Version(version)):
                raise SystemExit(
                    f"{args.metadata} records spaCR {metadata.get('version')}, "
                    f"not {version}")
        else:
            metadata = lookup_release_metadata(
                version, attempts=args.attempts, delay=args.delay)
        if args.lookup_only:
            print(json.dumps(metadata, indent=2, sort_keys=True))
            return 0
        for path in sync_release_metadata(args.root, metadata):
            print(path)
    else:
        for path in collect_installers(
                args.source, args.destination, args.readme, args.setup,
                args.branch, args.localized_readme_dir,
                release_version=args.release_version):
            print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
