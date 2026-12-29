## spaCR 1.6.0.5: full notes

These notes add the technical details to the [summary](release_notes_1.6.0.5.md). They list the changes since 1.6.0.4. The settings schema is 1273, as before.

### The page on PyPI

PyPI has shown descriptions in reStructuredText as raw text since 7 December 2026 ([pypi/warehouse issue 21102](https://github.com/pypi/warehouse/issues/21102)). `twine check` does not report this. The description of the package is now `README_PYPI.md` with the type `text/markdown`; the README on GitHub is still reStructuredText. The commit a release was built from is in an HTML comment at the end of the description, which PyPI does not show.

The tests render the page the way PyPI does and look at the pictures, the links, the headings and the visible text. The extra `dev` therefore installs `readme-renderer` with its Markdown renderer.

### `spacr store reown-fields`

A cell at a field seam that its nearest field missed can be rescued: its outline from another field is laid into the nearest field, where it gets a new row and a new label. Versions before 1.6.0.4 could rescue one cell twice. `reown-fields` removed only the row that owns a rescued cell, so the row of the first rescue stayed. It became a cell of its own, and the new rescue got the same field and label.

`reown-fields` now starts from the segmented copies only. It leaves out the owners of rescued cells and every row that the mask pass of the well (`ops_maskpass_<well>.parquet`) marks as rescued. In the ownership table `rescue_source_field` is set on every copy of a rescued cell, so that column alone does not tell which rows were added.

Two checks stop the command and the phase `ph_ownership` before anything is written, on a dry run too:

- two rows with the same field and label;
- rows with a label above the highest one in the masks of their field, which an earlier rescue left.
