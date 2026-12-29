"""The commit in a release's description, and the check of it before the upload.

1.6.0.2 was uploaded to PyPI and then stopped: the description had become a
short page without a link to the release commit, and only the step after the
upload looked for one.
"""
from __future__ import annotations

import importlib.util
import runpy
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SHA = "0123456789abcdef0123456789abcdef01234567"


def _setup(monkeypatch, commit):
    """The arguments ``setup.py`` gives setuptools in a build of ``commit``, or in one that is no release."""
    import setuptools

    if commit is None:
        monkeypatch.delenv("SPACR_PYPI_README_REF", raising=False)
    else:
        monkeypatch.setenv("SPACR_PYPI_README_REF", commit)
    captured = {}
    monkeypatch.setattr(setuptools, "setup", lambda **kwargs: captured.update(kwargs))
    monkeypatch.chdir(ROOT)
    captured["namespace"] = runpy.run_path(str(ROOT / "setup.py"))
    return captured


def _release():
    spec = importlib.util.spec_from_file_location("release_source_check", ROOT / "packaging/release.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _wheel(folder, version, description):
    with zipfile.ZipFile(folder / f"spacr-{version}-py3-none-any.whl", "w") as archive:
        archive.writestr(f"spacr-{version}.dist-info/METADATA", (
            f"Metadata-Version: 2.1\nName: spacr\nVersion: {version}\n"
            f"Description-Content-Type: text/markdown\n\n{description}").encode("utf-8"))


def _published(version, description):
    return {"info": {"name": "spacr", "version": version, "description": description}}


def test_the_description_of_a_release_passes_the_check_made_after_the_upload(tmp_path, monkeypatch):
    built = _setup(monkeypatch, SHA)
    version, text = built["namespace"]["VERSION"], built["long_description"]
    _wheel(tmp_path, version, text)
    release = _release()
    assert release.verify_pypi_source(tmp_path, _published(version, text), version, SHA) == SHA
    with pytest.raises(ValueError, match="exact release source pin"):
        release.verify_pypi_source(tmp_path, _published(version, text), version, "b" * 40)


def test_the_commit_does_not_depend_on_the_readme_text(monkeypatch):
    built = _setup(monkeypatch, SHA)
    short = (ROOT / "README_PYPI.md").read_text(encoding="utf-8")
    assert SHA not in short and built["namespace"]["long_description_for"]() == short
    assert built["long_description"].startswith(short) and SHA in built["long_description"][len(short):]


def test_the_page_does_not_show_the_note(monkeypatch):
    if sys.platform == "win32" and sys.version_info < (3, 14):
        pytest.importorskip("comrak", reason="no Windows wheel of comrak below Python 3.14")
    from readme_renderer.markdown import render

    built = _setup(monkeypatch, SHA)
    pages = []
    for text in (built["long_description"], built["namespace"]["long_description_for"]()):
        pages.append(render(text))
        assert pages[-1] is not None
    assert SHA not in pages[0] and pages[0].strip() == pages[1].strip()


def test_another_build_has_the_readme_only_and_a_short_name_of_a_commit_is_refused(monkeypatch):
    built = _setup(monkeypatch, None)
    assert built["long_description"] == (ROOT / "README_PYPI.md").read_text(encoding="utf-8")
    monkeypatch.setenv("SPACR_PYPI_README_REF", SHA[:12])
    with pytest.raises(ValueError, match="full lowercase commit SHA"):
        built["namespace"]["release_source_note"]()
