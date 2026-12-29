## spaCR 1.6.0.5

Release 1.6.0.5 is a small release. It corrects the page of spaCR on PyPI, which was shown as raw text, and one problem in the command that names the owners of cells at field seams again in finished OPS projects. Measurements, settings and file formats are the same as in 1.6.0.4.

The [full notes](https://github.com/EinarOlafsson/spacr/blob/v1.6.0.5/docs/notes/release_notes_1.6.0.5_full.md) have the technical details of what changed.

### Required actions

None for projects made with 1.6.0.4.

For an update from 1.6.0.3 or earlier, the required actions of [1.6.0.4](https://github.com/EinarOlafsson/spacr/releases/tag/v1.6.0.4) apply too. New measurements use other feature definitions since that version.

### Fixed

- Fixed a problem where the project page on PyPI was shown as raw text without pictures. The page is now written in Markdown.
- Fixed a problem where `spacr store reown-fields` could give two cells the same number. This happened only in OPS projects from an earlier version in which a cell at a field seam had been rescued twice.

### Improved

- `spacr store reown-fields` and the phase `ph_ownership` stop before they write anything when two rows describe the same object, or when cells of an earlier rescue are left. The message names the well, the fields and the cells. A dry run gives the same message.

### Known issues

- `spacr store reown-fields` starts from the stored masks of the project. When it stops with the message above, run the phase `ph_ownership` for that well again.
- The API reference is not fully translated, and the video tutorials show an earlier version.

### Upgrading

```bash
python -m pip install --upgrade "spacr==1.6.0.5"
```

Desktop installers are listed under **Assets** below.
