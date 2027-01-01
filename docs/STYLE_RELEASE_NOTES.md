# spaCR release notes, in the style of NumPy and pandas

This page is the rule for every release text. `python tools/require_release_notes.py <version>` checks the form, and the release workflow refuses a text that leaves it. The general rules are in docs/STYLE_USER_TEXT.md.

Maintainer, 2027-01-01: "read the releases from NumPy and Pandas, and then style all releases like that".

Sources read on 2027-01-01: NumPy 2.4.6, 2.5.5 and 2.6.0 release bodies and doc/release/upcoming_changes/README.rst; pandas 3.1.0 and 3.1.2 release bodies and doc/source/whatsnew. Look at a current one before a large release: `gh api repos/numpy/numpy/releases/latest --jq .body`, `gh api -H 'Accept: application/vnd.github.raw' repos/pandas-dev/pandas/contents/doc/source/whatsnew/v3.1.0.rst`.

## What the two projects do

| | NumPy | pandas | spaCR takes |
|---|---|---|---|
| Opening | one plain paragraph: what kind of release, what it is about | the same | one paragraph |
| Python versions | "This release supports Python versions 3.12-3.15." | - | NumPy's sentence |
| Highlights | bullets, feature releases only | 2-3 bullets | bullets, feature releases only |
| New feature | own heading that names the function, then a short explanation with code | the same | the same |
| Changed behaviour | "Compatibility notes" | "Backwards incompatible API changes" | "Compatibility notes" |
| Bug fixes | headings or PR list | grouped by area: "Bug in `X` raising `Y` when Z" | pandas' sentence, grouped by area |
| Regressions | - | "Fixed a regression in `X` ..." | the same |
| Speed | "Performance improvements and changes" | "Performance improvement in `X` ..." | pandas' sentence |

## Order of the sections

Leave out a section that has nothing in it. Never change the order or the names.

1. `# spaCR <version> Release Notes`
2. `Released on YYYY-MM-DD.`
3. Opening paragraph, 1 to 4 sentences. First sentence: "spaCR X is a patch release that ..." / "spaCR X is a feature release that ...". Then the Python versions.
4. `## Highlights`: feature releases only, 3 to 7 bullets, one line each.
5. `## Compatibility notes`: everything that changes a result, a file, a default or a script. This is the section a user must read.
6. `## Deprecations` and `## Expired deprecations`: what will go, what has gone, and what to use instead.
7. `## New features`
8. `## Improvements`
9. `## Performance improvements`
10. `## Bug fixes`
11. `## Known issues`
12. `## Installation`

## How to write each entry

**Name the thing first.** The entry starts with, or its heading contains, the function, setting, command, phase, column or window concerned, in backticks. A reader searches for `ph_ownership`, not for "a problem".

- **New feature, compatibility note, larger improvement**: `### ` heading with the name, in sentence case, no full stop. Then 1 to 5 sentences: what it does, how it is used, the default, what it does not do. Add a command or setting line as an indented code block when it helps.
  - `### New setting `ops_ph_shifted_pixels``
  - `### `ph_measure` and later phases no longer need the raw images`
- **Compatibility note**: old behaviour ("Previously ..."), new behaviour ("now"), and the way back or the action. In this order, in the present and past tense.
- **Small improvement**: one bullet, full sentence: "`spacr store empty-uncovered` now accepts `--workers`."
- **Speed**: "Performance improvement in `X` when ...". Numbers only when measured, with what they were measured on.
- **Bug**: "Bug in `X` <gerund> when Z". One bullet, one bug.
  - "Bug in `ph_ownership` raising `ValueError: 'x' must be finite` when a rescued cell was covered completely by other rescued cells."
  - "Bug in Motility ignoring `frame_interval_s` and `pixel_size_um`."
  - Say when stored results are wrong because of it, and what repairs them; if that needs an action, it also goes into the compatibility notes.
- **Regression** (it worked in an earlier version): "Fixed a regression in `X` ...", and name the version that broke it.
- More than about 8 bugs: group them under `### OPS`, `### Make Masks`, `### Measure`, `### Timelapse`, `### Classify`, `### Annotate and Database Browser`, `### Plots and statistics`, `### Projects and stores`, `### Application`, `### Packaging`. Inside a group, sort so that bugs of the same function stand together.
- **Known issue**: one bullet, present tense, with the way round it.

## What stays out

- "Fixed a problem where ...": use "Bug in ...".
- Bold lead-ins ("**Joined cells**: ..."): use a heading or start with the name.
- Headings like "Check first", "Required actions", "Improved", "New", "Upgrading".
- Praise and feelings: pleased, exciting, powerful, better, easy. Addressing the reader: you, your, we, our. Exclamation marks.
- Internal numbers and words: item 1295, train, schema 1254 (unless a user types it), ledger, gate, chain.
- How it was tested, and which session, person or dataset found it.
- The same change in two sections, except a bug that also needs an action.
- Repeating the notes of an earlier release. Link it: "See also the compatibility notes of [1.6.0.4](...)".
- A claim that was not checked in the code or the full notes.

The general text rule of the repository, docs/STYLE_USER_TEXT.md, holds too (`python tools/text_lint.py --surface docs`).

## Format

- Markdown that also works in Home's News panel, which draws only headings, bullets, `code`, **bold** and links: one paragraph is one line (no hard wraps), no tables, no HTML, no fenced blocks; commands as a line indented by four spaces.
- Dates as YYYY-MM-DD. Settings with their value: `output_layout='v1'`.
- alpha features: "(alpha)" at the end of the heading or bullet.
- Patch release: about 1 page. Feature release: as long as needed, because the highlights carry the reader.
- Technical detail that only a developer needs stays in docs/notes/release_notes_<version>_full.md, linked in the opening.

## Template

```markdown
# spaCR 1.6.0.8 Release Notes

Released on 2027-01-15.

spaCR 1.6.0.8 is a patch release that fixes bugs discovered after the 1.6.0.7 release. The [full notes](https://github.com/EinarOlafsson/spacr/blob/v1.6.0.8/docs/notes/release_notes_1.6.0.8_full.md) hold the technical details.

This release supports Python versions 3.11-3.15.

## Compatibility notes

### `setting_name` now defaults to `'value'`

Previously `setting_name` was `'old'`, so that .... It is now `'value'`. Set `setting_name='old'` for the previous behaviour. Settings files saved by an earlier version keep the old value.

## New features

### New command `spacr store something`

`spacr store something PROJECT` does ....

    spacr store something PROJECT --apply

## Improvements

- `X` now accepts `--workers`.

## Performance improvements

- Performance improvement in `X` when ....

## Bug fixes

- Bug in `X` raising `ValueError` when ....

## Known issues

- `Y` does ... when .... Use `Z` instead.

## Installation

spaCR 1.6.0.8 can be installed from PyPI:

    python -m pip install --upgrade "spacr==1.6.0.8"

Installers for Windows, macOS and Linux are attached to this release. Issues can be reported on the [spaCR issue tracker](https://github.com/EinarOlafsson/spacr/issues).
```

## Workflow

1. Collect: `git log v<last>..origin/nightly`, the feature files of the items, and the changed defaults. Every entry is traced to the code.
2. Sort each change by the question "does it change what an existing project or script gives?". Yes: compatibility notes.
3. Write the entries, then the opening and the highlights last.
4. `python tools/require_release_notes.py <version>` and `python tools/text_lint.py --surface docs`.
5. After publication the workflow puts the text on GitHub. To change a published text: edit the file, `gh release edit v<version> --notes-file docs/notes/release_notes_<version>.md`, then `python tools/build_release_notes.py` for the News panel, and commit both.

## Checklist before publishing

- [ ] Sections in the order above, none empty, names unchanged
- [ ] Every entry names its function, setting, command or window
- [ ] Every changed default gives the old value, the new value and the way back
- [ ] Every bug that left wrong values says so and names the repair
- [ ] No "Fixed a problem where", no bold lead-ins, no internal numbers, no you/we
- [ ] Python versions and install command carry the right version
- [ ] Read once as a user who only wants to know: must I do something?
