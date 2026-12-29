## spaCR 1.6.0.6

Release 1.6.0.6 corrects how the pooled screen module (OPS) measures a channel that was shifted to fit the others. Where such a channel has no image, its values are now empty and no longer 0. The release also corrects a problem with cells at field seams, and the page on PyPI is now the README of GitHub without some sections.

The [full notes](https://github.com/EinarOlafsson/spacr/blob/v1.6.0.6/docs/notes/release_notes_1.6.0.6_full.md) have the technical details of what changed.

### Required actions

- Finished OPS projects with a shifted phenotype channel keep their values. `spacr store empty-uncovered PROJECT` counts the cells concerned, and with `--apply` it empties the values that have no image. Nothing is measured again, the old values are kept, and `--restore` puts them back. Build the tables of the plate again afterwards.
- Finish an OPS well that is measured in part with the settings file it was started with.

Other modules and OPS projects without a shifted channel need no action.

For an update from 1.6.0.3 or earlier, the required actions of [1.6.0.4](https://github.com/EinarOlafsson/spacr/releases/tag/v1.6.0.4) apply too.

### New

- The setting `ops_ph_min_channel_coverage` says how much of a cell, nucleus or cytoplasm a shifted channel must cover. The default 1 asks for every pixel. (alpha)
- `spacr store empty-uncovered` applies this rule to a finished OPS project. (alpha)

### Fixed

- Fixed a problem where pixels without an image were measured as 0 at the rim of a shifted channel. This changes the values of that channel for the cells at the rim; the cell, its genotype and its other channels stay.
- Fixed a problem where `spacr store recompute-features` refused a well whose cells at field seams had been assigned again. Tables of the earlier assignment had been left behind.

### Improved

- The phase `ph_ownership` stops before it writes a table when a cell at a field seam is both moved to another field and refused, and names the cell.
- `aggregate` and the TVN profiles refuse wells of which only some have empty values at the rim of a shifted channel. The message names the wells and the command that corrects them.
- The page on PyPI is the README of GitHub without some sections.
- The README names Python 3.15, which is supported on Linux.

### Known issues

- The TVN profiles and the classifier use the median of a feature where a cell has no value for it.
- Crops and embeddings still show the rim without an image as black.
- The API reference is not fully translated, and the video tutorials show an earlier version.

### Upgrading

```bash
python -m pip install --upgrade "spacr==1.6.0.6"
```

Desktop installers are listed under **Assets** below.
