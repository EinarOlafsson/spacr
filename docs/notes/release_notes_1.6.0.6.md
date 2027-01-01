# spaCR 1.6.0.6 Release Notes

Released on 2026-12-30.

spaCR 1.6.0.6 is a patch release that fixes how the pooled screen module (OPS) measures a shifted channel where it has no image, and a bug with cells at field seams. The [full notes](https://github.com/EinarOlafsson/spacr/blob/v1.6.0.6/docs/notes/release_notes_1.6.0.6_full.md) hold the technical details.

This release supports Python versions 3.11-3.15.

## Compatibility notes

### Values of a shifted channel are empty where the channel has no image

A phenotype channel that is shifted to fit the others has a rim without an image. Previously this rim was measured as 0, which lowered the intensities of the cells there and changed their texture and correlation. A cell, nucleus or cytoplasm with a pixel outside the image now has an empty value for that channel. The cell, its genotype and its other channels stay. Set `ops_ph_min_channel_coverage` to `None` for the previous behaviour. Settings files saved by an earlier version keep it.

Finished projects keep their values until they are corrected. The first command counts the cells concerned, the second empties the values, and `--restore` puts the old values back. Nothing is measured again. The tables of the plate are built again afterwards.

    spacr store empty-uncovered PROJECT
    spacr store empty-uncovered PROJECT --apply

`aggregate` and the TVN profiles refuse a mixture of corrected and uncorrected wells and name the wells. A well that is measured in part is finished with the settings file it was started with. Projects without a shifted channel, and the other modules, are not affected.

See also the compatibility notes of [1.6.0.4](https://github.com/EinarOlafsson/spacr/releases/tag/v1.6.0.4) for an update from 1.6.0.3 or earlier.

## New features

### New setting `ops_ph_min_channel_coverage` (alpha)

`ops_ph_min_channel_coverage` is the share of a cell, nucleus or cytoplasm that a shifted channel must cover to be measured. The default 1 requires every pixel.

### New command `spacr store empty-uncovered` (alpha)

`spacr store empty-uncovered` applies the same rule to a finished OPS project, from its stored masks and shifts.

## Improvements

- `ph_ownership` now stops before it writes a table when a cell at a field seam is both moved to another field and refused, and names the cell.
- The project page on PyPI is now the README of the GitHub repository without some sections.

## Bug fixes

- Bug in `ph_measure` measuring pixels without an image as 0 at the rim of a shifted channel.
- Bug in `spacr store recompute-features` refusing a well whose cells at field seams had been assigned again, because tables of the earlier assignment had been left behind.

## Known issues

- The TVN profiles and the classifier use the median of a feature where a cell has no value for it.
- Crops and embeddings still show the rim without an image as black.
- The API reference is not fully translated, and the video tutorials show an earlier version.

## Installation

spaCR 1.6.0.6 can be installed from PyPI:

    python -m pip install --upgrade "spacr==1.6.0.6"

Installers for Windows, macOS and Linux are attached to this release. Issues can be reported on the [spaCR issue tracker](https://github.com/EinarOlafsson/spacr/issues).
