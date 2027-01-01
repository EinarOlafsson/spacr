# spaCR user-facing text

This rule applies to every string a spaCR user reads: setting tooltips and help, public API docstrings, command-line help, Qt labels, tooltips and dialogs, error and warning messages, README.rst, release notes, the documentation pages under docs/ and the pages generated from setting help. It applies to every session that writes spaCR text (WS, Home and Codex). Release notes also follow docs/STYLE_RELEASE_NOTES.md. `python tools/text_lint.py` checks it; see "Checking" below.

## The rule

User-facing text is cold, factual and scientific. Each sentence is a declarative statement of what is stored, computed, returned or required, with names, units and defaults.

## Required

- Declarative sentences in the present tense: "Original images are moved to orig/ after each field is written."
- The name of the setting, file, column, table or function concerned, in code formatting.
- Units for every quantity (pixels, µm, seconds, GB, grey levels) and the default value of every setting.
- The condition under which a statement holds, stated as a condition: "With ops_pixel_read_gate on, a pixel call is accepted only when the sequencing reads name the same guide."
- Errors state what failed, the value or path involved, and the setting or action that resolves it.
- A change between releases states the old behaviour, the new behaviour and the setting that restores the old one, if any.

## Banned

- Headline lead-ins and bold sentence-fragment openers at the start of a line or bullet, for example `**Why 1.6.0.0.**`, `**At a glance**` and `**Things you need to do.**`. A bold term followed by a colon (a definition label such as `**Measure**: ...`) is allowed; section titles are headings.
- Addressing or reassuring the reader: `you`, `your`, `yourself`, `we`, `our`, `safe`, `don't worry`, `behind your back`, `need a look`, `simply`, `just`, `easy`, `sorry`.
- Promises and marketing: `faster and lighter`, intensifying `much` (`much faster`, `much better`), `great`, `seamless`, `magic`, `obviously`.
- Exclamation marks and questions in prose. Confirmation dialogs state the action and its effect; the buttons carry the choice.
- Metaphors and idioms. The reviewed list is `IDIOM_PHRASES` in tests/test_user_facing_tone.py; the linter imports it.
- Process talk that the user does not act on: `checksum`, `byte for byte`, and descriptions of how a result was verified. The word `checksum` appears only in error and command-line text that states an actual mismatch, for example `checksum mismatch: <file>`. It never appears in release notes, README.rst, tooltips, setting help, docstrings or documentation pages.

Code spans, fenced and literal blocks, URLs, identifiers and quoted UI labels or commands are not prose; the rules above do not apply inside them.

## Bad and good examples from spaCR

Each pair gives the source of the original text, the original, and a version that follows the rule.

1. docs/notes/release_notes_1.6.0.0.md.
   - Bad: `**Why 1.6.0.0.** The default way spaCR stores images and measurements changes, so existing scripts and tools that read the old files need a look.`
   - Good: Images are written to one fov.ome.zarr per project. Measurements are written to Parquet tables indexed by spacr.duckdb; measurements.db is no longer written.
2. docs/notes/release_notes_1.6.0.0.md.
   - Bad: `**Your originals are safe.** Once a field is verified, the original images move into orig/, byte for byte identical to what you gave spaCR.`
   - Good: Original images are moved to orig/ after each field is written.
3. docs/notes/release_notes_1.6.0.0.md.
   - Bad: `**Old projects still open.** Nothing is converted behind your back. Old measurement databases can be converted on request (see Upgrading).`
   - Good: Projects written by earlier versions are read without conversion. `spacr store migrate` converts a measurements.db to a spaCR store (see Upgrading).
4. docs/notes/release_notes_1.6.0.0.md.
   - Bad: `**Faster and lighter.** Measure is about four times faster, and the OPS phenotype measurement no longer stalls on memory pressure (see Speed and memory).`
   - Good: Measure runs in about one quarter of the 1.5.1.7 run time. The OPS phenotype measurement no longer stalls under memory pressure (see Speed and memory).
5. docs/notes/release_notes_1.6.0.0.md.
   - Bad: `**Things you need to do.** Re-run, or replay with an old settings file, any OPS run that you want to compare exactly with a 1.5.1.7 result; retrain old custom cell classifiers.`
   - Good: Exact comparison of an OPS run with a 1.5.1.7 result requires a re-run, or a replay with the 1.5.1.7 settings file. Custom cell classifiers trained before 1.6.0.0 must be retrained.
6. Setting `illumination_dark` (spacr/illumination.py).
   - Bad: `Leave at zero unless you measured it from a dark frame: it is not identifiable from the images themselves`
   - Good: (float) - Camera dark offset in raw counts, subtracted before the gain is applied. Default 0. The offset cannot be estimated from the images; set it only from a dark-frame measurement.
7. Setting `illumination_degree` (spacr/illumination.py).
   - Bad: `Raising it lets the surface follow finer structure and, past about 6, start absorbing the cells you are trying to measure.`
   - Good: Higher orders follow finer structure. Above order 6 the fitted surface includes signal from cells.
8. OPS settings help (spacr/ops_settings.py).
   - Bad: `A row you set yourself keeps your value.`
   - Good: A row set explicitly keeps its value.
9. OPS settings help (spacr/ops_settings.py).
   - Bad: `Only the metadata is rewritten; every chunk is checked byte for byte.`
   - Good: Only the metadata is rewritten; chunk data is unchanged.
10. AI provider setting (spacr/ops_settings.py).
    - Bad: `or claude, codex or gemini, each the command-line tool signed in with your own account.`
    - Good: (str) - AI provider: spacr_hosted (spaCR AI, free), or claude, codex or gemini, each run through its command-line tool and the account signed in to it.
11. Example data help (spacr/example_archives.py).
    - Bad: `Use an already downloaded test dataset or your own local images while offline.`
    - Good: Offline, only a downloaded test dataset or local images are available.
12. Qt string (spacr/qt/ai/providers.py).
    - Bad: `To use your own provider account, connect your own Claude, Codex or Gemini CLI under Preferences → AI → Providers.`
    - Good: A personal provider account is used once a Claude, Codex or Gemini CLI is connected under Preferences → AI → Providers.
13. Qt string (spacr/qt/ai/issue_preview.py).
    - Bad: `The text below will be posted to the PUBLIC spaCR GitHub repository only if you press Send report.`
    - Good: The text below is posted to the public spaCR GitHub repository when Send report is pressed.
14. Qt dialog (spacr/qt/model_install.py).
    - Bad: `It can take several minutes; spaCR stays usable while it runs. Install it now?`
    - Good: Installation takes several minutes and runs in the background. Install installs the package; Cancel leaves the environment unchanged.
15. Qt string (spacr/portable_paths.py).
    - Bad: `its parent folder {parent} does not exist either; is the drive or share mounted?`
    - Good: Parent folder {parent} does not exist. The drive or network share that holds it is not mounted, or the path is misspelled.
16. Error message (spacr/example_data.py).
    - Bad: `Nothing was kept, so pressing again is safe.`
    - Good: The partial download was deleted. The download can be started again.
17. Error message (spacr/ml.py).
    - Bad: `Drop alpha, or fit 'ridge' if you want a penalised model.`
    - Good: alpha applies only to the 'ridge' model. Remove alpha, or set the model to 'ridge' for a penalised fit.
18. Error message (spacr/mixed_gpu.py).
    - Bad: `spaCR does not fall back to the CPU here -- a fit you asked to run on the GPU and that quietly ran on the CPU is the slow run you were avoiding, reported as the fast one.`
    - Good: regression_backend='torch' with device={} requires a CUDA device, and none responded: {}. The fit does not fall back to the CPU.
19. Command-line help (spacr/crashreport.py).
    - Bad: `Bundle the log, settings, versions and last run into one file you can attach to a bug report.`
    - Good: Write the log, settings, versions and last run to one file for a bug report.
20. Command-line help (spacr/crashreport.py).
    - Bad: `what you were doing when it went wrong`
    - Good: Action in progress when the error occurred.
21. API docstring (spacr/ome_zarr.py).
    - Bad: `**Chunked.** The array is stored as a grid of independently compressed blocks,`
    - Good: The array is stored as a grid of independently compressed chunks.

## Scope

| Surface | Text scanned |
|---|---|
| `settings` | Setting tooltips, help and descriptions outside spacr/qt |
| `api` | Docstrings of public modules, classes, functions and methods, as published by the API reference |
| `cli` | argparse `help`, `description` and `epilog` strings |
| `qt` | `tr()` strings, widget text and tooltips, message boxes |
| `errors` | Literal parts of `raise X(...)` messages |
| `docs` | README.rst, docs/notes/** and docs/source/**, without generated pages, static assets and translation catalogs |
| `generated` | docs/source/_generated/settings_flow.rst and Notebooks/reference/*.md, built from setting help |

The `generated` pages repeat strings that are also scanned on the `settings` surface. They are scanned as their own surface, with their own baseline keys, so that a fault in a generator is reported against the page it writes.

### Source notes under docs/notes/spacr/

docs/notes/spacr/ holds 510 Markdown files of developer prose that tools/extract_source_notes.py lifted out of code comments. A source note is scanned only when a published page names it. The finding on nightly 5a6f26931c:

- The Sphinx site does not build docs/notes. docs/source/conf.py sets `exclude_patterns` to `_autoapi_templates/**` and `_generated/**` and has no path into docs/notes. No toctree, `include` or `literalinclude` in docs/source names docs/notes, and no file in docs/source contains the string `docs/notes/spacr/`.
- README.rst and Notebooks/** contain no `docs/notes` path.
- No Qt, CLI, setting or error string in spacr/ contains a `docs/notes` path. The GUI help index (spacr/qt/help_api_index.py) names docs/notes/spacr/qt/help_api_index.md only in its module docstring.
- Two public module docstrings, which the API reference publishes, name a source note: spacr/qt/night_themes.py names docs/notes/spacr/qt/night_themes.md, and spacr/qt/help_api_index.py names docs/notes/spacr/qt/help_api_index.md. These two notes are in scope.
- The private function `spacr.plaque._to_detector_channel_order` names docs/notes/spacr/plaque.md. Private docstrings are not published, so that note is out of scope.
- The other 508 source notes are not published and are not scanned.

`published_source_notes()` in tools/text_lint.py repeats this search on every run. A source note enters scope as soon as a published page names it.

## Checking

`python tools/text_lint.py` scans every surface listed above in under 60 seconds, without importing spaCR. Each violation is printed as `file:line rule [match] sentence`.

- `--surface settings|api|cli|qt|errors|docs|generated` limits the scan; the option is repeatable.
- `--all` prints every violation, including those in the baseline; `--json` prints a JSON list; `--summary` prints counts per surface, rule and file.
- `--path FILE` adds a Markdown or rst file to the scan.
- `tools/text_lint_baseline.json` lists the violations present on 2026-12-10, keyed by file, surface, rule and a hash of the normalised sentence. Line numbers are not part of the key.
- tests/test_user_text_lint.py fails on a violation that is not in the baseline and on a baseline entry that no longer occurs. After a violation is removed, `python tools/text_lint.py --update-baseline` deletes its entry. That option never adds entries; `--rebuild-baseline` adds entries and is a maintainer decision only.

Rules checked by the linter: `second-person`, `first-person`, `bold-opener`, `exclamation`, `question`, `banned-word` and `idiom`.
