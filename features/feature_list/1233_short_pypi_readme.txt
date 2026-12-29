1233 — A SHORT PYPI README OF ITS OWN, WITH A TEST OF ITS SIZE AND SHAPE
=====================================================================
Lifecycle: new
Status: done

Request (1.6.0.2 list): publish a short PyPI-specific README instead of the
converted 58 KB GitHub page.

What changed. README_PYPI.rst (about 1.7 KB, 51 lines) is the package
description: what spaCR is, install, one quick start, links to the docs,
tutorials, GitHub, the full README, the preprint and the DOI. setup.py
long_description_for(root) now returns that file; it ships in the sdist
(MANIFEST.in), so a wheel built from the sdist reads the same text. The GitHub
README.rst is unchanged. pypi_readme() (the converter from item 488) stays in
setup.py and stays covered by its tests, now fed README.rst directly.

Decisions.
- Cap: 4096 bytes and 80 lines. The page needs five short blocks; at about
  1.7 KB there is room to grow without becoming a second full README, and the
  old description was over 14 times the cap.
- Shape: sections spaCR, Install, Quick start, Documentation and source, in
  that order; every image, image target and link is an absolute https URL; no
  raw html and no include; readme_renderer (the renderer twine check uses)
  renders it with no warnings. twine itself is not installed offline here; the
  release job still runs twine check --strict.
- Tests: tests/test_pypi_short_readme.py (6 tests; 4 fail on the old setup.py).
  tests/test_pypi_readme_images.py and ..._layout_survives_the_renderer.py now
  build the converted README explicitly, since setup no longer ships it.

Output impact: only the PyPI package description changes. No Funk or PERISCOPE
output is touched. Nothing uploaded to PyPI.

Changed 2026-12-29 (Einar): the PyPI page is the GitHub README again, in Markdown, with whole sections left out (setup.py
PYPI_LEAVES_OUT: languages, install from source, model zoo, command-line reference, contributing, licensing, other work citing spaCR and a
few more). setup.py builds it from README.rst, so README_PYPI.md is no longer a file of the repository; an sdist carries the finished page
under that name. The converter of item 488 and its tests are replaced.
