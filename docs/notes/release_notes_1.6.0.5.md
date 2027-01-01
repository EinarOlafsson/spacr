# spaCR 1.6.0.5 Release Notes

Released on 2026-12-29.

spaCR 1.6.0.5 is a small patch release that fixes the project page on PyPI and a bug in `spacr store reown-fields`. Measurements, settings and file formats are the same as in 1.6.0.4. The [full notes](https://github.com/EinarOlafsson/spacr/blob/v1.6.0.5/docs/notes/release_notes_1.6.0.5_full.md) hold the technical details.

This release supports Python versions 3.11-3.15.

## Compatibility notes

There are no compatibility notes for projects made with 1.6.0.4. See the compatibility notes of [1.6.0.4](https://github.com/EinarOlafsson/spacr/releases/tag/v1.6.0.4) for an update from 1.6.0.3 or earlier.

## Improvements

- `spacr store reown-fields` and the phase `ph_ownership` now stop before they write anything when two rows describe the same object, or when cells of an earlier rescue are left. The message names the well, the fields and the cells. A dry run gives the same message.

## Bug fixes

- Bug in `spacr store reown-fields` giving two cells the same number in OPS projects from an earlier version in which a cell at a field seam had been rescued twice.
- Bug in the package description where the project page on PyPI was shown as raw text without pictures. The description is now written in Markdown.

## Known issues

- `spacr store reown-fields` starts from the stored masks of the project. When it stops with the message above, run the phase `ph_ownership` for that well again.
- The API reference is not fully translated, and the video tutorials show an earlier version.

## Installation

spaCR 1.6.0.5 can be installed from PyPI:

    python -m pip install --upgrade "spacr==1.6.0.5"

Installers for Windows, macOS and Linux are attached to this release. Issues can be reported on the [spaCR issue tracker](https://github.com/EinarOlafsson/spacr/issues).
