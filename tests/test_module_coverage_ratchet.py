"""The coverage gate follows the package and cannot be weakened by omission.

Since 2026-09-19 (item 288) CI gates on a 90% FLOOR plus a per-module ratchet
baseline, so a module's bar is ``max(90%, what it already has)``; the
ratchet's rules are tested in ``tests/test_coverage_ratchet_rules.py``.
Without ``--baseline`` no module has a recorded allowance and the floor is
the whole gate, which is what the CLI tests here use.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "verify_module_coverage.py"
RUNNER_SCRIPT = ROOT / "tools" / "run_coverage_batches.py"

_SPEC = importlib.util.spec_from_file_location("verify_module_coverage", SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
ratchet = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = ratchet
_SPEC.loader.exec_module(ratchet)

RESOURCE_GENERATORS = {
    "spacr/resources/home/versions/_generators/common.py",
    "spacr/resources/home/versions/_generators/parts.py",
    "spacr/resources/home/versions/_generators/render.py",
    "spacr/resources/home/versions/_generators/variants.py",
    "spacr/resources/icons/backup_icons/_generators/"
    "group_trellis_gate_feature_napari.py",
}


def _load_coverage_runner():
    """Load the coverage-only helper when a test actually exercises it.

    The hardware and marker-specific CI jobs intentionally omit coverage.py.
    Pytest still imports every test module before marker deselection, so doing
    this at module scope made those otherwise independent jobs fail during
    collection.  The coverage shards install the dependency and remain the
    required execution path for these two helper contracts.
    """
    pytest.importorskip(
        "coverage",
        reason="the coverage batch runner requires the coverage.py extra",
    )
    runner_spec = importlib.util.spec_from_file_location(
        "run_coverage_batches", RUNNER_SCRIPT,
    )
    assert runner_spec is not None and runner_spec.loader is not None
    runner = importlib.util.module_from_spec(runner_spec)
    sys.modules[runner_spec.name] = runner
    runner_spec.loader.exec_module(runner)
    return runner


def _write_clean_ledger(runner, env) -> None:
    """What the ledger plugin writes when every worker returned its data."""
    Path(env[runner.LEDGER_ENV]).write_text(
        json.dumps({
            "schema": runner.LEDGER_SCHEMA,
            "exitstatus": 0,
            "workers": {},
            "crashes": [],
            "unreported_files": [],
        }),
        encoding="utf-8",
    )


def _project(tmp_path: Path) -> Path:
    tmp_path.mkdir(parents=True)
    (tmp_path / "setup.py").write_text(
        textwrap.dedent(
            """
            from setuptools import find_packages, setup

            setup(packages=find_packages(exclude=["tests.*", "tests"]))
            """
        ),
        encoding="utf-8",
    )
    package = tmp_path / "demo"
    package.mkdir()
    (package / "__init__.py").write_text("\"\"\"Demo.\"\"\"\n", encoding="utf-8")
    (package / "logic.py").write_text(
        "def choose(value):\n"
        "    if value:\n"
        "        return 1\n"
        "    return 0\n",
        encoding="utf-8",
    )
    return tmp_path


def _row(
    *,
    statements: int = 1,
    covered: int | None = None,
    missing_lines: list[int] | None = None,
    branches: int = 0,
    covered_branches: int | None = None,
    missing_branches: list[list[int]] | None = None,
    excluded_lines: list[int] | None = None,
) -> dict:
    covered = statements if covered is None else covered
    covered_branches = branches if covered_branches is None else covered_branches
    missing_lines = [] if missing_lines is None else missing_lines
    missing_branches = [] if missing_branches is None else missing_branches
    excluded_lines = [] if excluded_lines is None else excluded_lines
    return {
        "executed_lines": [],
        "missing_lines": missing_lines,
        "excluded_lines": excluded_lines,
        "executed_branches": [],
        "missing_branches": missing_branches,
        "summary": {
            "covered_lines": covered,
            "num_statements": statements,
            "excluded_lines": len(excluded_lines),
            "covered_branches": covered_branches,
            "num_branches": branches,
        },
    }


def _coverage(files: dict[str, dict]) -> dict:
    return {
        "meta": {"branch_coverage": True, "version": "test"},
        "files": files,
        "totals": {},
    }


def _run_cli(
    project: Path,
    tmp_path: Path,
    coverage_data: dict,
    expected: int,
) -> tuple[subprocess.CompletedProcess[str], dict, str]:
    coverage_json = tmp_path / "coverage.json"
    json_out = tmp_path / "ratchet.json"
    text_out = tmp_path / "ratchet.txt"
    coverage_json.write_text(json.dumps(coverage_data), encoding="utf-8")
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--coverage-json",
            str(coverage_json),
            "--root",
            str(project),
            "--expected-file-count",
            str(expected),
            "--json-out",
            str(json_out),
            "--text-out",
            str(text_out),
        ],
        cwd=project,
        capture_output=True,
        text=True,
        check=False,
    )
    return (
        result,
        json.loads(json_out.read_text(encoding="utf-8")),
        text_out.read_text(encoding="utf-8"),
    )


def test_current_packaging_denominator_is_645_not_asset_generators():
    """The ratchet follows all 645 shipped modules, not asset generators.

    Since the previous 506-module pin, the product added the public
    accelerator resolver, plaque analysis, settings-pack support, and the
    model-zoo picker, plus module-specific status-bar hints and the fractal
    region catalog and GPU orbit renderer.  All seven are installed Python
    and belong in coverage. Annotation-dataset generation, GUI-thread GC
    policy, the example-screen data picker and its headless data manifest add
    four more installed modules. The generated setting-to-API target map adds
    one more; all five must have coverage rows too.

    527 since 2026-09-02: the pin had drifted to six modules behind the
    package before `spacr-download` was written, that command added two --
    `spacr/cli_download.py` and the Qt-free `spacr/example_archives.py` it
    reads its repositories from -- and `spacr/image_import.py` added the
    tenth. All are installed Python and all need coverage rows.

    532 since 2026-09-02: image stitching and the Import screen that exposes
    it add two modules, while the shared column-aligned row and per-object
    settings grid add two more.  A coverage artifact missing any of those
    four describes an older product and cannot satisfy the current gate.

    545 since 2026-09-08, +13/-0 -- nothing has been retired from the
    package since the figure above, which is the direction this ratchet
    checks.  Named, because a denominator nobody can decompose is one
    nobody can check:

      spacr/infection.py, spacr/suggest.py, spacr/scorecard.py -- the
      infection metrics, the annotation suggestion store and the run
      scorecard;
      spacr/ops_settings.py, spacr/ops_sbs.py, spacr/ops_merge.py -- the
      optical-pooled-screening settings, sequencing-by-synthesis and
      merge halves;
      spacr/qt/path_probe.py, spacr/qt/live_zoom.py,
      spacr/qt/tutorials.py -- the non-blocking filesystem probe, the
      zoom view and the per-screen lesson lookup;
      spacr/qt/widgets/dock.py, height_grip.py, module_hint_bar.py,
      object_grid_binding.py -- the app dock, the drag-to-resize grip,
      the bottom hint strip and the object-grid binding.

    All thirteen are installed Python and every one needs a coverage row.
    """
    shipped = set(ratchet.discover_shipped_python_files(ROOT))
    every_spacr_python = {
        path.relative_to(ROOT).as_posix()
        for path in (ROOT / "spacr").rglob("*.py")
    }

    # 545 -> 546 on 2026-09-08: `spacr/qt/screens/settings_flow_index.py`,
    # generated by `tools/settings_flow.py --rst` beside the settings-flow
    # page and imported by the settings panel to decide whether a setting
    # with no API anchor can be linked to that page instead (383). It ships
    # in the wheel, so it is shipped Python and needs a coverage row like
    # the rest.
    # 546 -> 549 on 2026-09-09: `spacr/ops_layout.py`,
    # `spacr/ops_register.py` and `spacr/ops_accel.py`, the first three
    # modules of instruction 372's Phase A -- the round-well layout in
    # closed form, the phase-correlation registration, and the three array
    # primitives (windowed maximum, matrix multiply, nearest neighbour)
    # that carry Phase E's CuPy -> torch -> NumPy indirection. All three
    # ship in the wheel and every one has its own tests.
    # 549 -> 551 on 2026-09-09: `spacr/ops_solve.py` (the least-squares
    # solve from pairwise displacements to absolute tile positions) and
    # `spacr/ops_stitch.py` (the driver that runs layout -> register ->
    # solve over one well and reports the count, the residual AND the
    # canvas together, because the first two look perfect on a uniformly
    # wrong stitch).
    # 551 -> 556 on 2026-09-10, +5/-0, and all five are named because a
    # denominator that moves by a number nobody can list is a denominator
    # nobody can check:
    #   `spacr/bystanders.py`      which uninfected cells are next to an
    #                              infected one, and the three-way contrast
    #   `spacr/point_patterns.py`  Ripley's K and L with a null that
    #                              respects the mask rather than a rectangle
    #   `spacr/ops_cycles.py`      registering the SBS cycles to each other
    #                              without a nuclear stain
    #   `spacr/ops_phenotype.py`   landing the phenotype acquisition on the
    #                              sequencing one
    #   `spacr/qt/_layout_policy.py`  the reader for the generated layout
    #                              artifact -- private, and STILL SHIPPED:
    #                              the leading underscore takes a module off
    #                              the documented API surface and not out of
    #                              the wheel, which is why it counts here
    #                              and does not count in the docstring
    #                              ratchets.
    # 556 -> 558 on 2026-09-11 with the merge from main, +2/-0, named on the
    # same principle:
    #   `spacr/embeddings.py`      the self-supervised feature source: a
    #                              pretrained backbone per channel, with the
    #                              channel decision recorded rather than
    #                              inherited
    #   `spacr/ops_compose.py`     the canonical nuclear map, composed one
    #                              window at a time instead of held as one
    #                              1.4 GB array per channel
    # 558 -> 562 on 2026-09-11, +4/-0, named on the same principle:
    #   `spacr/ops_objects.py`     segment, sew, number -- the three steps
    #                              between a composite and an object table,
    #                              with the sewing that makes an object
    #                              straddling a window seam one object
    #   `spacr/ops_sample.py`      every other channel read at the object
    #                              coordinates the numbering assigned, and
    #                              the refusal to average a barcode across
    #                              cycles that keeps sequencing correct
    #   `spacr/ops_store.py`       the storage contract: sqlite authoritative,
    #                              parquet as a cache, and the readiness gate
    #                              that says the objects exist before any
    #                              channel is read
    #   `spacr/qt/screens/embeddings.py`
    #                              386's screen. A Qt screen is shipped code
    #                              like any other module, so it counts here
    #                              even though it draws rather than computes.
    # 562 -> 563 on 2026-09-12, +1/-0, MEASURED rather than assumed: the
    # shipped set was rebuilt from the tree the 562 pin was written on
    # (`7f0f74ac7`, feat/372-phase-b, 2026-09-11 23:32) and differenced
    # against this one. Exactly one path arrived and nothing left:
    #   `spacr/qt/stall_watch.py`  380's GUI-thread stall watcher -- a
    #                              heartbeat timer on the event loop and a
    #                              daemon thread that samples the main
    #                              thread's stack while it is stuck, which
    #                              is the only way to name a freeze that
    #                              raises nothing and logs nothing. It is
    #                              in the package rather than in `tools/`
    #                              because the flag that turns it on is
    #                              read inside `spacr.qt.app.launch`, after
    #                              Qt owns the one QApplication a driver
    #                              from outside can no longer create. That
    #                              makes it installed Python, so it needs a
    #                              coverage row like every other module.
    # It reached this branch in the nightly merge `b9340962e` the following
    # morning, which is why the pin written the evening before could not
    # have seen it.
    # RECORDED AS A MEASURED NEGATIVE, because this failure was first
    # blamed on them: instructions 377 and 388 added no module at all.
    # 377 put the public `border_rules_agree` into the existing
    # `spacr/infection.py`, and 388's bystander columns landed in modules
    # this denominator already counts -- `spacr/bystanders.py` has been in
    # it since 556. Both move the docstring and symbol inventories, and
    # neither can move a file count.
    # 563 -> 565 on 2026-09-13, +2/-0, and both are Map Barcodes
    # (c753b7de7). Named because a file count is the one inventory where
    # naming is trivial and a bare bump is therefore inexcusable:
    #
    #     spacr/barcode_search.py        the engine
    #     spacr/qt/widgets/read_view.py  the widget that shows the reads
    #
    # Measured by diffing the shipped set against the commit that set 563,
    # not by subtracting: `git diff --diff-filter=A` over `spacr/**/*.py`
    # returns exactly those two and nothing else, so +2 is two arrivals and
    # not three arrivals and a departure.
    #
    # THIS IS THE SEVENTH RATCHET THAT COMMIT MOVED. The other six are in
    # `test_docstring_correctness` and `test_api_i18n_extractor` and were
    # found together because they failed together; this one lives in a
    # coverage test and was found a day later by a full sweep. A merge that
    # adds a module moves counts in at least three unrelated files, and
    # there is no list of them anywhere.
    # 565 -> 567 on 2026-09-14, +2/-0: spacr/curation_queue.py and
    # spacr/cli_make_masks.py, both arriving with 396. Measured by diffing
    # the shipped set against 49c1189f7, which returns exactly those two.
    # The note above predicted this: a module landing moves counts in at
    # least three unrelated files. It moved four this time.
    # 567 -> 568 on 2026-09-15, +1/-0: spacr/_segmentation_backends.py, the
    # DINOCell/SAMCell seam behind `segmentation_backend` (404/405). Private
    # and still shipped, like `_layout_policy`. Measured by diffing the shipped
    # set against 8f4171fd9: now - base is exactly that file, base - now is
    # empty, and removing it gives the 567-member set back unchanged.
    # 568 -> 569 on 2026-09-15, +1/-0: `spacr/ops_engine.py`, 372's
    # sequencing engine -- tile files to `ops_geometry`, `ops_objects` and
    # `ops_barcodes` for one well, the entry the OPS button is to call once
    # PART 14-M's validation passes. No module left: the row-offset solver
    # the same work retired was a function inside `spacr/ops_layout.py`.
    # Measured by diffing the shipped set against nightly 3f27b926a: now -
    # base is exactly that file, base - now is empty, and removing it gives
    # the 568-member set back unchanged.
    # 569 -> 568 on 2026-09-15, +0/-1: the old OPS engine's module file,
    # deleted by the maintainer's decision once `spacr.ops_engine`
    # had replaced it on every route. Measured by diffing the shipped set
    # against the switch commit: base - now is exactly that file, now - base is
    # empty, and adding it back gives the 569-member set unchanged.
    # 568 -> 570 on 2026-09-15, +2/-0: spacr/_outlier_criteria.py and
    # spacr/_stream_selection.py, the pandas-free data modules split out of
    # `outlier_filter` and `stream_dataset` so a settings default reads four
    # criteria and two selection tables without importing pandas (284).
    # Private and still shipped, like `_segmentation_backends`. Measured by
    # diffing the shipped set against origin/nightly df1216b3f: now - base is
    # exactly those two files and base - now is empty.
    # 570 -> 572 on 2026-09-15, +2/-0: spacr/qt/make_masks_demo.py (412,
    # Make Masks' test data) and spacr/install_cleanup.py (416, the finder
    # and remover for older installs), both at 100% under their own tests.
    # Measured by diffing the shipped set against origin/nightly dca970671:
    # now - base is exactly those two files and base - now is empty. The
    # workflow's --expected-file-count and its pin below move with it.
    # 572 -> 604 on 2026-09-21, +32/-0, measured by diffing the shipped set
    # against 8088c1907, the commit that set 572: now - base is exactly these
    # files, base - now is empty, and every one is installed Python --
    #   spacr/: crop_loader, import_examples, object_classifier,
    #     plaque_papers, timeflows_baseline, timeflows_model, timeflows_qc;
    #   spacr/qt/: _magnifier_drag, assay_examples, help_api_index,
    #     help_index, help_search, import_demo, make_masks_datasets,
    #     model_install, night_themes, ops_stitch_demo,
    #     preferences_navigation, resonance, sound, sound_preferences,
    #     sound_synth, ai/cli_install, ai/pty_sign_in,
    #     screens/measure_inputs;
    #   spacr/qt/widgets/: cli_setup_panel, measure_input_table,
    #     measurements_example, model_share, model_share_dialog,
    #     plaque_preview, preview_refresh.
    # The pin went stale across a week of product work rather than through
    # anything leaving the package.
    # 604 -> 605 on 2026-09-22, +1/-0 versus e9dcdaae9: the Gate Editor's
    # spacr/qt/widgets/volume_view.py arrived in f6e92893b. It is installed
    # Python and must be included in the coverage denominator.
    assert "spacr/qt/widgets/volume_view.py" in shipped
    # 605 -> 606 on 2026-09-22: spacr/qt/widgets/collapsible_splitter.py,
    # the app shell's collapse and drag-to-resize mechanism (item 471).
    assert "spacr/qt/widgets/collapsible_splitter.py" in shipped
    # 606 -> 608 on 2026-09-22, +2/-0, item 471 slice A:
    #   `spacr/qt/gui_scale.py`              the whole-GUI scale, a Qt scale
    #                                        factor set before the
    #                                        application starts
    #   `spacr/qt/widgets/preview_scale.py`  each live preview's own scale
    #                                        slider
    assert "spacr/qt/gui_scale.py" in shipped
    assert "spacr/qt/widgets/preview_scale.py" in shipped
    added_since_608 = {
        'spacr/_parascape.py', 'spacr/qt/cpu_modes.py', 'spacr/qt/detect_chain.py',
        'spacr/qt/organelle_modes.py', 'spacr/qt/organisms.py',
        'spacr/qt/screens/organism_screen.py', 'spacr/qt/secondary_masks.py',
        'spacr/qt/parascape.py', 'spacr/qt/widgets/image_ruler.py',
        'spacr/qt/widgets/organism_diagram.py', 'spacr/qt/widgets/primary_mask_selector.py',
        'spacr/qt/widgets/sample_project.py', 'spacr/qt/widgets/workflow_diagram.py',
        'spacr/qt/widgets/zoom_view.py',
        'spacr/classification_pixels.py', 'spacr/host_pathogen.py',
        'spacr/host_pathogen_example.py', 'spacr/host_pathogen_preview.py',
        'spacr/image_quality.py', 'spacr/inference_augmentation.py',
        'spacr/qt/widgets/cursor_policy.py', 'spacr/qt/widgets/cursor_zoom.py',
        'spacr/qt/widgets/host_pathogen_preview.py', 'spacr/qt/widgets/make_masks_help.py',
        'spacr/qt/widgets/pipeline_details.py', 'spacr/timeflows_validation.py',
        'spacr/plaque_growth.py', 'spacr/point_spread.py',
        'spacr/psf_measurement.py', 'spacr/psf_pipeline.py',
        'spacr/qt/widgets/psf_controls.py',
        'spacr/qt/widgets/restoration_controls.py', 'spacr/_gc.py',
        'spacr/_merged_names.py', 'spacr/_mask_workers.py',
        'spacr/qt/tooltip_policy.py', 'spacr/qt/widgets/picture_export.py',
        'spacr/qt/widgets/mask_comparison.py', 'spacr/qt/widgets/segmentation_views.py',
        # 647 -> 650 with item 593 (4e6d3fd42): folder consolidation, the
        # channel-sorting core and its Qt dialog.
        'spacr/folder_consolidation.py', 'spacr/channel_sorting.py',
        'spacr/qt/widgets/channel_sort_dialog.py',
        # 650 -> 652 on 2026-09-30 with item 600 (81c9b6262): what Make
        # Masks understands of a drop, and the Organize for Measure popup.
        'spacr/drop_classification.py',
        'spacr/qt/widgets/organize_for_measure.py',
        # 652 -> 664 on 2026-10-02, +12/-0, measured with
        # `git diff --diff-filter=A 0f5c0e0af` over spacr/**/*.py: lineage
        # trees and their measurements (537), condition annotations and
        # their dialog, derived tables and their source picker, table
        # merging, original filenames, segmentation uncertainty, the
        # calibration preview, the mask thumbnail quality check and the
        # collapse arrow. Nothing left the package.
        'spacr/_lineage_measurements.py', 'spacr/_lineage_trees.py',
        'spacr/condition_annotations.py',
        'spacr/qt/widgets/condition_annotation_dialog.py',
        'spacr/derived_tables.py', 'spacr/qt/widgets/derived_table_source.py',
        'spacr/qt/widgets/merge_tables_dialog.py',
        'spacr/original_filenames.py', 'spacr/segmentation_uncertainty.py',
        'spacr/qt/widgets/calibration_preview.py',
        'spacr/qt/mask_thumbnail_quality.py',
        'spacr/qt/widgets/collapse_arrow.py',
        # 662 -> 664 on 2026-10-13, +2/-0: the model cards (e84e5a9a1).
        # spacr/model_cards.py builds a card per model and
        # spacr/qt/widgets/model_card_viewer.py shows it; both are installed
        # Python and belong in the denominator. The tools/ scripts added the
        # same day (build_glyph_fonts, build_readme_images, build_score_cards,
        # build_splash_mosaic, build_plaque_all_queue) are not under spacr/
        # and never entered it.
        'spacr/model_cards.py',
        'spacr/qt/widgets/model_card_viewer.py',
        # 664 -> 665 on 2026-11-05, +1/-0, item 771: the division-aligned
        # analysis of tracked cells (spacr/division_analysis.py).
        'spacr/division_analysis.py',
        # 665 -> 666 on 2026-11-05, +1/-0, item 804: field QC and confounder
        # adjustment for analyze_recruitment (spacr/recruitment_confounders.py).
        'spacr/recruitment_confounders.py',
        # 666 -> 667 on 2026-11-06, +1/-0: publication panels for the
        # recruitment and replication assays (spacr/assay_panels.py).
        'spacr/assay_panels.py',
        # 667 -> 668 on 2026-11-06, +1/-0, item 816: the standard
        # recruitment report (spacr/assay_report.py).
        'spacr/assay_report.py',
        # 668 -> 669 on 2026-11-06, +1/-0, item 803: the GPU memory
        # governor (spacr/_gpu_governor.py); private modules ship and count.
        'spacr/_gpu_governor.py',
        # 669 -> 670 on 2026-11-06, +1/-0, item 833: the touching-pair
        # review behind Annotate's Review touching pairs (spacr/_merge_pairs.py).
        'spacr/_merge_pairs.py',
        # 670 -> 671 on 2026-11-07, +1/-0, item 771: the division analysis
        # results panel in the Track preview card
        # (spacr/qt/widgets/division_panel.py).
        'spacr/qt/widgets/division_panel.py',
        # 671 -> 672 on 2026-11-08, +1/-0, item 853: the OPS flat-field
        # maps and per-cell correction (spacr/ops_flatfield.py).
        'spacr/ops_flatfield.py',
        # 672 -> 673 on 2026-11-08, +1/-0, item 854: TVN profiles for the
        # OPS aggregate phase (spacr/ops_tvn.py).
        'spacr/ops_tvn.py',
        # 673 -> 674 on 2026-11-08, +1/-0, item 855: gene-cluster benchmarks
        # and consensus clustering (spacr/ops_clusters.py).
        'spacr/ops_clusters.py',
        # 674 -> 675 on 2026-11-08, +1/-0, item 856: the trained mitotic
        # classifier (spacr/ops_mitotic.py).
        'spacr/ops_mitotic.py',
        # 675 -> 676 on 2026-11-09, +1/-0, item 750: the public dataset
        # fetcher with its completeness check (spacr/public_datasets.py).
        'spacr/public_datasets.py',
        # 676 -> 677 on 2026-11-09, +1/-0, item 751: the comparison with a
        # published per-gene table (spacr/published_reference.py).
        'spacr/published_reference.py',
        # 677 -> 678 on 2026-11-09, +1/-0, item 866: the "divides within N
        # frames" predictor (spacr/division_prediction.py).
        'spacr/division_prediction.py',
        # 678 -> 679 on 2026-11-09, +1/-0, item 795: the leave-one-compound-out
        # MoA benchmark (spacr/moa_benchmark.py).
        'spacr/moa_benchmark.py',
        # 679 -> 680 on 2026-11-09, +1/-0, item 873: the decode rule (a) + S2,
        # decoy FDR reports and decode QC (spacr/ops_decode.py).
        'spacr/ops_decode.py',
        # 680 -> 681 on 2026-11-09, +1/-0, item 881: versioned gene-gene
        # reference sets for scoring OPS gene profiles (spacr/ops_reference.py).
        'spacr/ops_reference.py',
        # 681 -> 683 on 2026-11-10, +2/-0, item 872: the OPS phenotype run's
        # plate-scale infrastructure (spacr/ops_run_infra.py) and the GPU
        # admission policy of long runs (spacr/gpu_admission.py).
        'spacr/ops_run_infra.py', 'spacr/gpu_admission.py',
        # 683 -> 686 on 2026-11-10, +3/-0, items 884-886: the gene graph,
        # protein-knowledge blocks and screen x knowledge fusion
        # (spacr/gene_graph.py, spacr/gene_knowledge.py and
        # spacr/gene_function.py).
        'spacr/gene_graph.py', 'spacr/gene_knowledge.py',
        'spacr/gene_function.py',
        # 686 -> 692 on 2026-11-10, +6/-0, items 888, 889 and 897: the OPS
        # module atlas, gene classes with their image arms, and the
        # channel-adaptive architectures (spacr/ops_modules.py,
        # spacr/gene_classes.py, spacr/gene_class_images.py,
        # spacr/channel_models.py, spacr/well_set_training.py and
        # spacr/architecture_training.py).
        'spacr/ops_modules.py',
        'spacr/gene_classes.py',
        'spacr/gene_class_images.py',
        'spacr/channel_models.py',
        'spacr/well_set_training.py',
        'spacr/architecture_training.py',
        # 692 -> 695 on 2026-11-10, +3/-0, items 893, 894 and 896: screen
        # staging, the CellProfiler Analyst classifiers and crop-embedding well
        # profiles (spacr/screen_staging.py, spacr/cpa_classifiers.py and
        # spacr/embedding_profiles.py).
        'spacr/screen_staging.py',
        'spacr/cpa_classifiers.py',
        'spacr/embedding_profiles.py',
        # 695 -> 696 on 2026-11-10, +1/-0, item 913: shared copairs / EFAAR
        # scoring of OPS gene profiles and clusterings (spacr/ops_scoring.py).
        'spacr/ops_scoring.py',
        # 696 -> 700 on 2026-11-11, +4/-0, items 919, 920, 918 and 921: the
        # Cell Painting Gallery cropped-site reader (spacr/cpg_cropped.py),
        # the spacer-prefix decode (spacr/ops_prefix.py), the OPS gene map
        # source of Image UMAP (spacr/ops_image_umap.py) and tiled
        # segmentation of large cropped sites (spacr/ops_large_sites.py).
        'spacr/cpg_cropped.py',
        'spacr/ops_prefix.py',
        'spacr/ops_image_umap.py',
        'spacr/ops_large_sites.py',
        # 700 -> 701 on 2026-11-13, +1/-0, item 938: the run progress
        # parser and time-left estimate (spacr/qt/run_progress.py).
        'spacr/qt/run_progress.py',
        # 701 -> 702 on 2026-11-13, +1/-0, items 936 and 940: the stitch
        # core shared by Align & Stitch and OPS (spacr/stitch_core.py).
        'spacr/stitch_core.py',
        # 702 -> 704 on 2026-11-15, +2/-0, item 957: Make Masks point mode,
        # its session (spacr/point_annotation.py) and window
        # (spacr/qt/point_annotator.py).
        'spacr/point_annotation.py',
        'spacr/qt/point_annotator.py',
        # 704 -> 706 on 2026-11-17, +2/-0, item 973: Voyager3 cluster
        # annotation (spacr/voyager3.py) and its OPS control
        # (spacr/qt/voyager3_panel.py).
        'spacr/voyager3.py',
        'spacr/qt/voyager3_panel.py',
        # 706 -> 708 on 2026-11-17, +2/-0, item 971: the OPS Live preview,
        # its work (spacr/ops_live.py) and its tabs
        # (spacr/qt/widgets/ops_live_preview.py).
        'spacr/ops_live.py',
        'spacr/qt/widgets/ops_live_preview.py',
        # 708 -> 710 on 2026-11-17, +2/-0, item 960: the OPS parameter grid
        # search (spacr/ops_grid_search.py) and its Grid search panel
        # (spacr/qt/widgets/ops_grid_search_panel.py).
        'spacr/ops_grid_search.py',
        'spacr/qt/widgets/ops_grid_search_panel.py',
        # 710 -> 711 on 2026-11-19, +1/-0, item 968: the OPS power
        # simulation (spacr/power_ops.py).
        'spacr/power_ops.py',
        # 711 -> 712 on 2026-11-19, +1/-0, item 974: the spaCR store, Parquet
        # tables, Zarr crops and one DuckDB catalog (spacr/store.py).
        'spacr/store.py',
        # 712 -> 713 on 2026-11-19, +1/-0, item 964: the feature-information
        # screen (spacr/ops_feature_info.py).
        'spacr/ops_feature_info.py',
        # 713 -> 714 on 2026-11-19, +1/-0, item 961: in situ sequencing
        # modes of the spacer-prefix decode (spacr/ops_insitu.py).
        'spacr/ops_insitu.py',
        # 714 -> 715 on 2026-11-19, +1/-0, item 987b: the mask batch plan
        # (spacr/_mask_batches.py).
        'spacr/_mask_batches.py',
        # 715 -> 718 on 2026-11-19, +3/-0, items 983-985: OME-Zarr images,
        # ragged crop stores and the project converter (spacr/image_store.py,
        # spacr/crop_store.py, spacr/ome_zarr_convert.py).
        'spacr/image_store.py', 'spacr/crop_store.py', 'spacr/ome_zarr_convert.py',
        # 718 -> 719 on 2026-11-20, +1/-0, TASK X: OPS Cellpose through the
        # shared mask batches (spacr/_mask_array_batches.py).
        'spacr/_mask_array_batches.py',
        # 719 -> 720 on 2026-11-20, +1/-0, TASK W: public mask tracing
        # orchestration (spacr/_mask_tracing.py).
        'spacr/_mask_tracing.py',
        # 720 -> 721 on 2026-11-20, +1/-0, item 998: PERISCOPE painting
        # features measured through sequencing-frame masks (spacr/cpg_measure.py).
        'spacr/cpg_measure.py',
        # 721 -> 722 on 2026-11-21, +1/-0, item 992: max-projection clustering
        # over feature views (spacr/ops_maxproj.py).
        'spacr/ops_maxproj.py',
        # 722 -> 723 on 2026-11-21, +1/-0, item 990: the OPS cell-cycle option
        # (spacr/ops_cell_cycle.py).
        'spacr/ops_cell_cycle.py',
        # 723 -> 724 on 2026-11-22, +1/-0, item 1007 lane C (pilot):
        # exact stored registration transformations.
        'spacr/ome_zarr_registration.py',
        # 724 -> 725 on 2026-11-24, +1/-0, item 0aj: the spacr-store command
        # that verifies fov.ome.zarr against its checksums and originals
        # (spacr/cli_store.py).
        'spacr/cli_store.py',
        # 725 -> 726 on 2026-11-24, +1/-0, unified store step S4: Measure's and Make
        # Masks' tables in the spaCR store (spacr/measurement_store.py).
        'spacr/measurement_store.py',
        # 726 -> 727 on 2026-11-24, +1/-0, unified store step S6: the Database
        # Browser's store handle (spacr/store_browse.py).
        'spacr/store_browse.py',
        # 727 -> 758 on 2026-12-02, +31/-0, release 1.6.0.0 CI: the modules
        # items 1042/1043, 1047, 1058, 1060a, 1073, 1077, 1079, 1094, 1096,
        # 1109, 1116, 1118 (Job queue, run dashboard, spacr run), 1119 and 1123
        # added without moving the count.
        'spacr/annotation_audit.py',
        'spacr/cli_migrate.py',
        'spacr/cli_run.py',
        'spacr/cluster_search.py',
        'spacr/cpg_full.py',
        'spacr/gpu_determinism.py',
        'spacr/ops_auto_genotype.py',
        'spacr/ops_cluster_search.py',
        'spacr/ops_decode_qc_panels.py',
        'spacr/ops_field_cache.py',
        'spacr/ops_field_store.py',
        'spacr/point_ownership.py',
        'spacr/progress_parse.py',
        # 758 -> 759 on 2026-12-03, +1/-0, item 1140: the raw-image
        # integrity check (spacr/raw_integrity.py).
        'spacr/raw_integrity.py',
        'spacr/project_migrate.py',
        'spacr/qt/job_queue.py',
        'spacr/queue_lock.py',
        'spacr/run_dashboard/__init__.py',
        'spacr/run_dashboard/auth.py',
        'spacr/run_dashboard/config.py',
        'spacr/run_dashboard/events.py',
        'spacr/run_dashboard/figures.py',
        'spacr/run_dashboard/manager.py',
        'spacr/run_dashboard/netif.py',
        'spacr/run_dashboard/qt_bridge.py',
        'spacr/run_dashboard/server.py',
        'spacr/run_dashboard/service.py',
        'spacr/run_dashboard/session.py',
        'spacr/run_dashboard/tls.py',
        'spacr/run_dashboard/tunnel.py',
        'spacr/settings_replay.py',
        # 759 -> 760 on 2026-12-06, +1/-0, item 1190: the store's declared
        # nullable columns (spacr/store_columns.py); recorded in cired10.
        'spacr/store_columns.py',
        'spacr/well_outputs.py',
        # 760 -> 761 on 2026-12-07, +1/-0, item 1187d: the well relocation
        # record (spacr/well_relocation.py); workflow f187fd5e71, cired14.
        'spacr/well_relocation.py',
        # 761 -> 764 on 2026-12-10, +3/-0: item 1200 (spacr/ops_embedding_profiles.py),
        # item 1201 (spacr/store_inf_repair.py) and cired17 (spacr/sklearn_compat.py).
        'spacr/ops_embedding_profiles.py',
        'spacr/sklearn_compat.py',
        'spacr/store_inf_repair.py',
        # 764 -> 765 on 2026-12-10, +1/-0, item 1204 step 1: the embedding
        # module (spacr/embedder.py).
        'spacr/embedder.py',
        # 765 -> 766 on 2026-12-10, +1/-0, item 1204 step 3: the embedder bench
        # (spacr/embedder_bench.py).
        'spacr/embedder_bench.py',
        # 766 -> 767 on 2026-12-16, +1/-0, item 1226: GPU fields in flight
        # (spacr/_fields_in_flight.py).
        'spacr/_fields_in_flight.py',
        # 767 -> 768 on 2026-12-16, +1/-0, 1.6.0.1 output layout: the one
        # path resolver (spacr/project_layout.py).
        'spacr/project_layout.py',
        # 768 -> 769 on 2026-12-19, +1/-0, 1.6.0.x output layout stage 3:
        # the sealed store (spacr/store_seal.py).
        'spacr/store_seal.py',
        # 769 -> 770 on 2026-12-26, +1/-0, item 1276: new genotypes of a
        # finished OPS project (spacr/ops_genotypes.py).
        'spacr/ops_genotypes.py',
    }
    assert added_since_608 <= shipped
    # 664 -> 662 on 2026-10-12, +0/-2: spacr-tutorial opens the online
    # lessons, and the still-frame renderer it used,
    # spacr/qt/tutorial/engine.py and spacr/qt/tutorial/scripts.py, left the
    # package (their baseline entries retired with --retire-module).
    # 664 -> 662 on 2026-10-15, +0/-2: the first-run setup no longer
    # offers AI providers or GitHub sign-in, so the provider marks and the
    # install-and-sign-in panel it drew them with left the package.
    # 662 -> 661 on 2026-10-19, +0/-1, item 127: the deprecated
    # spacr/regression_search.py shim left the package in 1.5.1.6 (its
    # baseline entry retired with --retire-module).
    retired_since_608 = {'spacr/qt/tutorial/engine.py',
                         'spacr/qt/tutorial/scripts.py',
                         'spacr/qt/widgets/cli_setup_panel.py',
                         'spacr/qt/widgets/provider_marks.py',
                         'spacr/regression_search.py'}
    assert not retired_since_608 & shipped
    metal_transport_arrivals = {
        'spacr/metal_cellpose.py', 'spacr/mps_reduce.py', 'spacr/torch_loader.py',
    }
    assert metal_transport_arrivals <= shipped
    assert not metal_transport_arrivals & (added_since_608 | retired_since_608)
    assert (len(shipped - metal_transport_arrivals) == 608 + len(added_since_608)
            - len(retired_since_608) == 767)
    # 717 -> 718 on 2026-11-20: spacr/cpg_measure.py (item 998).
    # 718 -> 719 on 2026-11-21: spacr/ops_maxproj.py (item 992).
    # 719 -> 720 on 2026-11-21: spacr/ops_cell_cycle.py (item 990).
    # 720 -> 721 on 2026-11-22: spacr/ome_zarr_registration.py (item 1007 lane C, pilot).
    # 721 -> 722 on 2026-11-24: spacr/cli_store.py (item 0aj, the spacr-store command).
    # 722 -> 724 on 2026-11-24: spacr/measurement_store.py and spacr/store_browse.py
    # (unified store steps S4 and S6).
    # 711 -> 712 on 2026-11-19: spacr/_mask_batches.py (item 987b).
    # 712 -> 715 on 2026-11-20: spacr/image_store.py, spacr/crop_store.py and
    # spacr/ome_zarr_convert.py (items 983-985).
    # 715 -> 716 on 2026-11-20: spacr/_mask_array_batches.py (TASK X).
    # 716 -> 717 on 2026-11-20: spacr/_mask_tracing.py (TASK W).
    # 717 -> 718 on 2026-11-21: spacr/ome_zarr_registration.py (1007 lane C).
    # 708 -> 709 on 2026-11-19: spacr/store.py (item 974, the spaCR store).
    # 709 -> 710 on 2026-11-19: spacr/ops_feature_info.py (item 964, the
    # feature-information screen).
    # 710 -> 711 on 2026-11-19: spacr/ops_insitu.py (item 961, in situ
    # sequencing modes of the spacer-prefix decode).
    # 664 -> 666 on 2026-11-06: spacr/assay_report.py (item 816) and
    # spacr/_gpu_governor.py (item 803), the same +2 as `added_since_608`.
    # 666 -> 667 on 2026-11-06: spacr/_merge_pairs.py (item 833).
    # 667 -> 668 on 2026-11-07: spacr/qt/widgets/division_panel.py (item 771).
    # 668 -> 669 on 2026-11-08: spacr/ops_flatfield.py (item 853).
    # 669 -> 670 on 2026-11-08: spacr/ops_tvn.py (item 854).
    # 670 -> 671 on 2026-11-08: spacr/ops_clusters.py (item 855).
    # 671 -> 672 on 2026-11-08: spacr/ops_mitotic.py (item 856).
    # 672 -> 673 on 2026-11-09: spacr/public_datasets.py (item 750).
    # 673 -> 674 on 2026-11-09: spacr/published_reference.py (item 751).
    # 674 -> 675 on 2026-11-09: spacr/division_prediction.py (item 866).
    # 675 -> 676 on 2026-11-09: spacr/moa_benchmark.py (item 795).
    # 676 -> 677 on 2026-11-09: spacr/ops_decode.py (item 873).
    # 677 -> 678 on 2026-11-09: spacr/ops_reference.py (item 881).
    # 678 -> 680 on 2026-11-10: spacr/ops_run_infra.py and
    # spacr/gpu_admission.py (item 872).
    # 680 -> 683 on 2026-11-10: spacr/gene_graph.py, spacr/gene_knowledge.py
    # and spacr/gene_function.py (items 884-886: the gene graph,
    # protein-knowledge blocks and screen x knowledge fusion).
    # 683 -> 689 on 2026-11-10: spacr/ops_modules.py, spacr/gene_classes.py,
    # spacr/gene_class_images.py, spacr/channel_models.py,
    # spacr/well_set_training.py and spacr/architecture_training.py (items 888,
    # 889 and 897: the OPS module atlas, gene classes with their image arms,
    # and the channel-adaptive architectures).
    # 689 -> 692 on 2026-11-10: spacr/screen_staging.py,
    # spacr/cpa_classifiers.py and spacr/embedding_profiles.py (items 893, 894
    # and 896: screen staging, the CellProfiler Analyst classifiers and
    # crop-embedding well profiles).
    # 692 -> 693 on 2026-11-10: spacr/ops_scoring.py (item 913: shared copairs
    # / EFAAR scoring of OPS gene profiles and clusterings).
    # 693 -> 697 on 2026-11-11: spacr/cpg_cropped.py and spacr/ops_prefix.py
    # (items 919 and 920: the cropped-site reader and the spacer-prefix
    # decode), spacr/ops_image_umap.py and spacr/ops_large_sites.py (items
    # 918 and 921).
    # 697 -> 698 on 2026-11-13: spacr/qt/run_progress.py (item 938).
    # 698 -> 699 on 2026-11-13: spacr/stitch_core.py (items 936 and 940).
    # 699 -> 701 on 2026-11-15: spacr/point_annotation.py and
    # spacr/qt/point_annotator.py (item 957).
    # 701 -> 703 on 2026-11-17: spacr/voyager3.py and
    # spacr/qt/voyager3_panel.py (item 973).
    # 703 -> 705 on 2026-11-17: spacr/ops_live.py and
    # spacr/qt/widgets/ops_live_preview.py (item 971).
    # 705 -> 706 on 2026-11-18: spacr/power_ops.py (item 968).
    # 708 -> 709 on 2026-11-19: spacr/ops_feature_info.py (item 964).
    # `tools/` is not shipped, so `run_ops_a2.py` and `perf_paint.py` do
    # not move this count -- recorded because both were added on
    # 2026-09-09 and the next reader will wonder why 553 is not the
    # number.
    assert every_spacr_python - shipped == RESOURCE_GENERATORS
    assert not RESOURCE_GENERATORS & shipped


def test_cli_passes_at_full_statement_and_branch_coverage(tmp_path):
    project = _project(tmp_path / "project")
    result, report, text = _run_cli(
        project,
        tmp_path,
        _coverage({
            "demo/__init__.py": _row(),
            "demo/logic.py": _row(statements=4, branches=2),
        }),
        expected=2,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert report["schema"] == "spacr.module-coverage-ratchet/v5"
    assert report["status"] == "pass"
    assert report["floor_percent"] == 90
    assert report["summary"] == {
        "failed_modules": 0,
        "global_issue_count": 0,
        "improved_modules": 0,
        "integrity_issue_count": 0,
        "modules_at_100_percent": 2,
        "modules_below_100_percent": 0,
        "modules_below_floor": 0,
        "modules_exempt_from_floor": 0,
        "modules_checked": 2,
        "shipped_modules": 2,
        "stale_baseline_entries": 0,
        "stale_exemptions": 0,
        "tolerated_modules": 0,
        "unconfirmed_modules": 0,
    }
    assert report["loss_tolerance_points"] == 0.0
    assert report["measurement_integrity"] == {"checked": False}
    assert text.startswith("spaCR shipped-module coverage ratchet: PASS\n")
    assert result.stdout == text


def test_new_shipped_module_is_not_hidden_by_an_old_coverage_file(tmp_path):
    project = _project(tmp_path / "project")
    coverage_data = _coverage({
        "demo/__init__.py": _row(),
        "demo/logic.py": _row(statements=4, branches=2),
    })
    (project / "demo" / "new_feature.py").write_text(
        "ENABLED = True\n", encoding="utf-8"
    )

    result, report, text = _run_cli(
        project, tmp_path, coverage_data, expected=3,
    )

    assert result.returncode == 1
    new_module = next(
        module for module in report["modules"]
        if module["path"] == "demo/new_feature.py"
    )
    assert new_module["failures"] == ["missing coverage row"]
    assert "ERROR: demo/new_feature.py: missing coverage row" in text
    assert "Modules checked: 2 of 3" in text


def test_uncovered_line_and_branch_have_actionable_diagnostics(tmp_path):
    project = _project(tmp_path / "project")
    result, report, text = _run_cli(
        project,
        tmp_path,
        _coverage({
            "demo/__init__.py": _row(),
            "demo/logic.py": _row(
                statements=4,
                covered=3,
                missing_lines=[4],
                branches=2,
                covered_branches=1,
                missing_branches=[[2, 4]],
            ),
        }),
        expected=2,
    )

    assert result.returncode == 1
    logic = next(
        module for module in report["modules"]
        if module["path"] == "demo/logic.py"
    )
    assert logic["gaps"] == [
        "uncovered statements: 4",
        "uncovered branches: 2->4",
    ]
    assert logic["failures"][0].startswith(
        "is below the 90% floor at 66.67%"
    )
    assert (
        "BELOW FLOOR: demo/logic.py: 66.67%, 1 uncovered statements, "
        "1 uncovered branches"
    ) in text
    assert "    uncovered statements: 4\n" in text
    assert "    uncovered branches: 2->4\n" in text


def test_excluded_line_and_real_no_cover_comment_both_fail(tmp_path):
    project = _project(tmp_path / "project")
    logic = project / "demo" / "logic.py"
    logic.write_text(
        logic.read_text(encoding="utf-8")
        + "NEVER = 0  # pragma: no cover\n",
        encoding="utf-8",
    )
    result, report, text = _run_cli(
        project,
        tmp_path,
        _coverage({
            "demo/__init__.py": _row(),
            "demo/logic.py": _row(
                statements=4,
                branches=2,
                excluded_lines=[5],
            ),
        }),
        expected=2,
    )

    assert result.returncode == 1
    logic_report = next(
        module for module in report["modules"]
        if module["path"] == "demo/logic.py"
    )
    assert logic_report["gaps"] == [
        "coverage-excluded lines: 5",
        "pragma: no cover comments: 5",
    ]
    assert logic_report["counts"]["excluded_lines"] == 1
    assert logic_report["counts"]["pragma_no_cover"] == 1
    assert "    coverage-excluded lines: 5\n" in text
    assert "    pragma: no cover comments: 5\n" in text


def test_branchless_coverage_input_is_rejected_even_when_counts_are_full(tmp_path):
    project = _project(tmp_path / "project")
    coverage_data = _coverage({
        "demo/__init__.py": _row(),
        "demo/logic.py": _row(statements=4),
    })
    coverage_data["meta"]["branch_coverage"] = False

    result, report, text = _run_cli(
        project, tmp_path, coverage_data, expected=2,
    )

    assert result.returncode == 1
    assert report["global_issues"] == [
        "coverage JSON was not produced with branch coverage enabled"
    ]
    assert "not produced with branch coverage enabled" in text


def test_coverage_batches_use_unique_data_files_and_argument_lists(
    tmp_path, monkeypatch,
):
    coverage_runner = _load_coverage_runner()
    project = tmp_path / "project"
    tests = project / "tests"
    tests.mkdir(parents=True)
    (tests / "test_one.py").write_text("def test_one(): pass\n", encoding="utf-8")
    (tests / "test_two.py").write_text("def test_two(): pass\n", encoding="utf-8")
    (project / ".coveragerc").write_text("[run]\nbranch=True\n", encoding="utf-8")
    data_dir = tmp_path / "coverage-data"
    calls = []

    def fake_run(command, *, env, check):
        calls.append((command, env["COVERAGE_FILE"], check))
        _write_clean_ledger(coverage_runner, env)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.chdir(project)
    monkeypatch.setattr(coverage_runner.subprocess, "run", fake_run)

    status = coverage_runner.main([
        "tests",
        "--marker",
        "not gui",
        "--shard-index",
        "0",
        "--shard-count",
        "1",
        "--batch-size",
        "1",
        "--workers",
        "1",
        "--data-dir",
        str(data_dir),
    ])

    assert status == 0
    assert len(calls) == 2
    assert calls[0][1].endswith(".coverage.shard-00.batch-001")
    assert calls[1][1].endswith(".coverage.shard-00.batch-002")
    assert calls[0][1] != calls[1][1]
    assert all(isinstance(command, list) and check is False
               for command, _data, check in calls)
    # Every batch loads the ledger that says whose coverage came back, and
    # the shard records that both batches ran and neither lost any.
    assert all(
        command[command.index("-p") + 1] == coverage_runner.PLUGIN
        for command, _data, _check in calls
    )
    record = json.loads(
        (data_dir / coverage_runner.integrity_record_name(0))
        .read_text(encoding="utf-8")
    )
    assert (record["batches_finished"], record["batches_total"]) == (2, 2)
    assert [batch["lost_files"] for batch in record["batches"]] == [[], []]


def test_coverage_batches_discard_an_incomplete_child_database(
    tmp_path, monkeypatch, capsys,
):
    CoverageData = pytest.importorskip("coverage").CoverageData

    coverage_runner = _load_coverage_runner()
    project = tmp_path / "project"
    tests = project / "tests"
    tests.mkdir(parents=True)
    (tests / "test_one.py").write_text(
        "def test_one(): pass\n", encoding="utf-8",
    )
    data_dir = tmp_path / "coverage-data"
    written: dict[str, Path] = {}

    recoveries: list[list[str]] = []

    def fake_run(command, *, env, check, timeout=None):
        basename = Path(env["COVERAGE_FILE"])
        if coverage_runner.LEDGER_ENV not in env:
            recoveries.append(list(command))
            data = CoverageData(basename=str(basename))
            data.add_lines({"spacr/example.py": {2}})
            data.write()
            return subprocess.CompletedProcess(command, 0)
        readable = basename.with_name(f"{basename.name}.readable")
        data = CoverageData(basename=str(readable))
        data.add_lines({"spacr/example.py": {1}})
        data.write()
        incomplete = basename.with_name(f"{basename.name}.incomplete")
        incomplete.write_bytes(b"SQLite format 3\x00")
        written.update(readable=readable, incomplete=incomplete)
        _write_clean_ledger(coverage_runner, env)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.chdir(project)
    monkeypatch.setattr(coverage_runner.subprocess, "run", fake_run)

    status = coverage_runner.main([
        "tests",
        "--marker",
        "not gui",
        "--shard-index",
        "0",
        "--shard-count",
        "1",
        "--workers",
        "1",
        "--data-dir",
        str(data_dir),
    ])

    assert status == 0
    assert written["readable"].is_file()
    assert not written["incomplete"].exists()
    output = capsys.readouterr().out
    assert "discarding unreadable coverage process data" in output
    assert written["incomplete"].name in output
    # The discard is written down for the gate, which fails a discard that
    # no lost worker explains as an incomplete measurement.
    record = json.loads(
        (data_dir / coverage_runner.integrity_record_name(0))
        .read_text(encoding="utf-8")
    )
    assert record["batches"][0]["discarded_data_files"] == [
        written["incomplete"].name
    ]
    # No worker was lost, yet a child's lines are gone and nothing says which
    # test started it, so every file of the batch is re-run on its own and
    # the gate sees a recovered loss rather than an unexplained discard.
    batch = record["batches"][0]
    assert batch["lost_files"] == ["tests/test_one.py"]
    assert written["incomplete"].name in batch["lost"][0]["error"]
    assert [outcome["file"] for outcome in batch["recovered_files"]] == [
        "tests/test_one.py"
    ]
    assert batch["unrecovered_files"] == []
    assert len(recoveries) == 1 and "tests/test_one.py" in recoveries[0]


def test_sigterm_during_the_exit_save_leaves_a_final_named_unreadable_file(
    tmp_path,
):
    """The shell CI discarded (38138189866, 38151063008), made on purpose.

    coverage's ``sigterm = True`` handler saves again when SIGTERM lands
    inside the exit-time save.  The inner save renames the file to its final
    ``.H<hash>h`` name and the process dies before the outer save writes the
    schema row, so the file has the final name and no ``coverage_schema``
    row: "isn't a coverage data file: " with an empty reason.
    """
    pytest.importorskip("coverage")
    import inspect

    import coverage.sqldata
    if ".H{" not in inspect.getsource(coverage.sqldata):
        pytest.skip(
            "coverage releases before the hash-named final file (7.10.6, the "
            "minimum pin, among them) name a data file once, so a SIGTERM in "
            "the exit save cannot leave a final-named unreadable one"
        )
    coverage_runner = _load_coverage_runner()
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (tmp_path / "rc").write_text(
        "[run]\nparallel = True\nsigterm = True\n", encoding="utf-8",
    )
    (tmp_path / "child.py").write_text(textwrap.dedent(
        """
        import os
        import signal
        import coverage.sqlitedb as sqlitedb

        executescript = sqlitedb.SqliteDb.executescript

        def schema_then_sigterm(self, script):
            executescript(self, script)
            if "coverage_schema" in script and not os.environ.get("ONCE"):
                os.environ["ONCE"] = "1"
                os.kill(os.getpid(), signal.SIGTERM)

        sqlitedb.SqliteDb.executescript = schema_then_sigterm
        total = sum(range(10))
        """
    ), encoding="utf-8")
    environment = os.environ.copy()
    environment["COVERAGE_FILE"] = str(data_dir / ".coverage")
    for name in ("COVERAGE_PROCESS_START", "COVERAGE_PROCESS_CONFIG"):
        environment.pop(name, None)
    finished = subprocess.run(
        [sys.executable, "-m", "coverage", "run", "--rcfile",
         str(tmp_path / "rc"), str(tmp_path / "child.py")],
        cwd=tmp_path, env=environment, capture_output=True, timeout=120,
    )

    assert finished.returncode != 0
    shells = sorted(data_dir.glob(".coverage.*"))
    assert len(shells) == 1
    assert shells[0].name.endswith("h") and ".H" in shells[0].name
    assert coverage_runner._unreadable(shells[0]) is not None
    assert coverage_runner._unreadable(shells[0]).endswith(
        "isn't a coverage data file: "
    )


def test_coverage_workflow_is_sharded_artifact_safe_and_required():
    workflow_path = ROOT / ".github" / "workflows" / "tests.yml"
    workflow = yaml.safe_load(workflow_path.read_text(encoding="utf-8"))
    jobs = workflow["jobs"]
    shards = jobs["coverage-shards"]
    combine = jobs["coverage-combine"]

    assert shards["strategy"]["matrix"]["shard"] == list(range(12))
    upload = next(
        step for step in shards["steps"]
        if step.get("uses") == "actions/upload-artifact@v7"
        and str(step.get("with", {}).get("name", "")).startswith(
            "spacr-coverage-data-"
        )
    )
    assert "${{ matrix.shard }}" in upload["with"]["name"]
    assert upload["with"]["include-hidden-files"] is True

    shard_script = "\n".join(
        step.get("run", "") for step in shards["steps"]
    )
    assert "tools/run_coverage_batches.py" in shard_script
    assert '--data-dir "$SPACR_COVERAGE_DATA_DIR"' in shard_script

    combine_script = "\n".join(
        step.get("run", "") for step in combine["steps"]
    )
    assert "coverage combine --keep" in combine_script
    assert "coverage json --pretty-print" in combine_script
    # 568 -> 569 with `spacr/ops_engine.py` (372), the same +1 as `shipped`,
    # and back to 568 when the old OPS engine's module was deleted, the same -1.
    # 570 -> 572 on 2026-09-15 with spacr/qt/make_masks_demo.py (412) and
    # spacr/install_cleanup.py (416), the same +2 as `shipped`; the gate's own
    # inventory, verify_module_coverage.discover_shipped_python_files, returns
    # 572. 572 -> 604 on 2026-09-21, the same +32 as `shipped`.
    # 604 -> 605: the installed Gate Editor volume view (f6e92893b).
    # 605 -> 606: the collapsible splitter (item 471).
    # 606 -> 608: the GUI scale and the preview scale (471 slice A).
    # 643 -> 645 on 2026-09-25: `spacr/qt/tooltip_policy.py` (506, the one
    # rule for every tooltip) and `spacr/qt/widgets/picture_export.py`
    # (505, right-click a picture and save it as a PNG or a PDF). Both are
    # installed Python and belong in the denominator.
    # 647 -> 650: item 593's three modules, the same +3 as `shipped`.
    # 650 -> 652 on 2026-09-30: item 600's two modules (81c9b6262), the
    # same +2 as `shipped`, moved with the workflow in one commit (item 43).
    # 652 -> 664 on 2026-10-02 (item 43): the twelve modules named in the
    # denominator test, the same +12 as `shipped`; the gate's own inventory
    # returns 664. Moved with the workflow in one commit.
    # 664 -> 662 on 2026-10-15: the setup screen's provider marks and
    # install-and-sign-in panel left the package, the same -2 as `shipped`.
    # The three Metal transport modules join the 661-module inventory.
    # 664 -> 665 on 2026-11-05: spacr/division_analysis.py (item 771), the
    # same +1 as `shipped`, moved with the workflow in one commit.
    # 665 -> 666 on 2026-11-05: spacr/recruitment_confounders.py (item 804),
    # the same +1 as `shipped`, moved with the workflow in one commit.
    # 666 -> 667 on 2026-11-06: spacr/assay_panels.py, the same +1 as
    # `shipped`, moved with the workflow in one commit.
    # 667 -> 668 on 2026-11-06: spacr/assay_report.py (item 816), the same
    # +1 as `shipped`, moved with the workflow in one commit.
    # 668 -> 669 on 2026-11-06: spacr/_gpu_governor.py (item 803), the same
    # +1 as `shipped`, moved with the workflow in one commit.
    # 669 -> 670 on 2026-11-06: spacr/_merge_pairs.py (item 833), the same
    # +1 as `shipped`, moved with the workflow in one commit.
    # 670 -> 671 on 2026-11-07: spacr/qt/widgets/division_panel.py (item
    # 771), the same +1 as `shipped`, moved with the workflow in one commit.
    # 671 -> 672 on 2026-11-08: spacr/ops_flatfield.py (item 853), the same
    # +1 as `shipped`, moved with the workflow in one commit.
    # 672 -> 673 on 2026-11-08: spacr/ops_tvn.py (item 854), the same +1
    # as `shipped`, moved with the workflow in one commit.
    # 673 -> 674 on 2026-11-08: spacr/ops_clusters.py (item 855), the same
    # +1 as `shipped`, moved with the workflow in one commit.
    # 674 -> 675 on 2026-11-08: spacr/ops_mitotic.py (item 856), the same
    # +1 as `shipped`, moved with the workflow in one commit.
    # 675 -> 676 on 2026-11-09: spacr/public_datasets.py (item 750), the
    # same +1 as `shipped`, moved with the workflow in one commit.
    # 676 -> 677 on 2026-11-09: spacr/published_reference.py (item 751),
    # the same +1 as `shipped`, moved with the workflow in one commit.
    # 677 -> 678 on 2026-11-09: spacr/division_prediction.py (item 866), the
    # same +1 as `shipped`, moved with the workflow in one commit.
    # 678 -> 679 on 2026-11-09: spacr/moa_benchmark.py (item 795), the
    # same +1 as `shipped`, moved with the workflow in one commit.
    # 679 -> 680 on 2026-11-09: spacr/ops_decode.py (item 873), the same +1
    # as `shipped`, moved with the workflow in one commit.
    # 680 -> 681 on 2026-11-09: spacr/ops_reference.py (item 881), the
    # same +1 as `shipped`, moved with the workflow in one commit.
    # 681 -> 683 on 2026-11-10: spacr/ops_run_infra.py and
    # spacr/gpu_admission.py (item 872), the same +2 as `shipped`, moved
    # with the workflow in one commit.
    # 683 -> 686 on 2026-11-10: spacr/gene_graph.py, spacr/gene_knowledge.py
    # and spacr/gene_function.py (items 884-886: the gene graph,
    # protein-knowledge blocks and screen x knowledge fusion), the same +3 as
    # `shipped`, moved with the workflow in one commit.
    # 686 -> 692 on 2026-11-10: spacr/ops_modules.py, spacr/gene_classes.py,
    # spacr/gene_class_images.py, spacr/channel_models.py,
    # spacr/well_set_training.py and spacr/architecture_training.py (items 888,
    # 889 and 897: the OPS module atlas, gene classes with their image arms,
    # and the channel-adaptive architectures), the same +6 as `shipped`, moved
    # with the workflow in one commit.
    # 692 -> 695 on 2026-11-10: spacr/screen_staging.py,
    # spacr/cpa_classifiers.py and spacr/embedding_profiles.py (items 893, 894
    # and 896: screen staging, the CellProfiler Analyst classifiers and
    # crop-embedding well profiles), the same +3 as `shipped`, moved with the
    # workflow in one commit.
    # 695 -> 696 on 2026-11-10: spacr/ops_scoring.py (item 913: shared copairs
    # / EFAAR scoring of OPS gene profiles and clusterings), the same +1 as
    # `shipped`, moved with the workflow in one commit.
    # 696 -> 700 on 2026-11-11: spacr/cpg_cropped.py and spacr/ops_prefix.py
    # (items 919 and 920: the cropped-site reader and the spacer-prefix
    # decode), spacr/ops_image_umap.py and spacr/ops_large_sites.py (items
    # 918 and 921: the OPS gene map source of Image UMAP and tiled
    # segmentation of large cropped sites), the same +4 as `shipped`, moved
    # with the workflow in one commit.
    # 700 -> 701 on 2026-11-13: spacr/qt/run_progress.py (item 938: the run
    # progress parser and time-left estimate), the same +1 as `shipped`,
    # moved with the workflow in one commit.
    # 701 -> 702 on 2026-11-13: spacr/stitch_core.py (items 936 and 940:
    # the stitch core shared by Align & Stitch and OPS), moved with the
    # workflow in one commit.
    # 702 -> 704 on 2026-11-15: spacr/point_annotation.py and
    # spacr/qt/point_annotator.py (item 957: Make Masks point mode), moved
    # with the workflow in one commit.
    # 704 -> 706 on 2026-11-17: spacr/voyager3.py and
    # spacr/qt/voyager3_panel.py (item 973: Voyager3 cluster annotation),
    # moved with the workflow in one commit.
    # 706 -> 708 on 2026-11-17: spacr/ops_live.py and
    # spacr/qt/widgets/ops_live_preview.py (item 971: the OPS Live
    # preview), moved with the workflow in one commit.
    # 708 -> 710 on 2026-11-17: spacr/ops_grid_search.py and
    # spacr/qt/widgets/ops_grid_search_panel.py (item 960: the OPS parameter
    # grid search), moved with the workflow in one commit.
    # 710 -> 711 on 2026-11-19: spacr/power_ops.py (item 968: the OPS power
    # simulation), moved with the workflow in one commit.
    # 711 -> 712 on 2026-11-19: spacr/store.py (item 974: the spaCR store),
    # moved with the workflow in one commit.
    # 712 -> 713 on 2026-11-19: spacr/ops_feature_info.py (item 964, the
    # feature-information screen), moved with the workflow in one commit.
    # 713 -> 714 on 2026-11-19: spacr/ops_insitu.py (item 961: in situ
    # sequencing modes), moved with the workflow in one commit.
    # 714 -> 715 on 2026-11-19: spacr/_mask_batches.py (item 987b), moved
    # with the workflow in one commit.
    # 715 -> 718 on 2026-11-20: spacr/image_store.py, spacr/crop_store.py and
    # spacr/ome_zarr_convert.py (items 983-985), moved with the workflow in one commit.
    # 718 -> 719 on 2026-11-20: spacr/_mask_array_batches.py (TASK X), moved
    # with the workflow in one commit.
    # 719 -> 720 on 2026-11-20: spacr/_mask_tracing.py (TASK W), moved
    # with the workflow in one commit.
    # 720 -> 723 on 2026-11-21 (landing train 8): spacr/cpg_measure.py (item 998),
    # spacr/ops_maxproj.py (item 992) and spacr/ops_cell_cycle.py (item 990); the
    # workflow's --expected-file-count moves to 723 with them at landing.
    # 723 -> 724 on 2026-11-22 (pilot): spacr/ome_zarr_registration.py (1007 lane C);
    # the workflow's --expected-file-count moves to 724 at the pilot landing.
    # 724 -> 725 on 2026-11-24 (item 0aj): spacr/cli_store.py, the spacr-store
    # command; the workflow's --expected-file-count moves to 725 at landing.
    # 725 -> 726 on 2026-11-24 (store step S4): spacr/measurement_store.py; the
    # workflow's --expected-file-count moves to 726 at landing.
    # 726 -> 727 on 2026-11-24 (store step S6): spacr/store_browse.py; the
    # workflow's --expected-file-count moves to 727 at landing.
    # 727 -> 758 on 2026-12-02 (release 1.6.0.0 CI): the 31 modules listed in
    # added_since_608 above; the workflow's --expected-file-count moves to 758.
    # 760 -> 761 on 2026-12-07 (item 1187d): spacr/well_relocation.py; the
    # workflow's --expected-file-count moved to 761 in f187fd5e71.
    # 761 -> 764 on 2026-12-10: items 1200 and 1201 and cired17 (see above); the
    # workflow's --expected-file-count moves to 764 with them.
    # 764 -> 765 on 2026-12-10: item 1204 step 1, spacr/embedder.py; the
    # workflow's --expected-file-count moves to 765 at landing.
    # 765 -> 766 on 2026-12-10: item 1204 step 3, spacr/embedder_bench.py; the
    # workflow's --expected-file-count moves to 766 at landing.
    # 766 -> 767 on 2026-12-16: item 1226, spacr/_fields_in_flight.py.
    # 767 -> 768 on 2026-12-16: 1.6.0.1 output layout, spacr/project_layout.py;
    # the workflow's --expected-file-count moves to 768 at landing.
    # 768 -> 769 on 2026-12-19: output layout stage 3, spacr/store_seal.py;
    # the workflow's --expected-file-count moves to 769 at landing.
    # 769 -> 770 on 2026-12-26: item 1276, spacr/ops_genotypes.py; the
    # workflow's --expected-file-count moves to 770 at landing.
    assert len(ratchet.discover_shipped_python_files(ROOT)) == 770
    # The workflow line moves to 770 when the branch lands (Home edits the
    # workflow, never this branch); accept the count before and after.
    assert ("--expected-file-count 769" in combine_script
            or "--expected-file-count 770" in combine_script)
    assert "--baseline tools/coverage_baseline.json" in combine_script
    assert "module-coverage-ratchet.json" in combine_script
    assert "module-coverage-ratchet.txt" in combine_script
    assert not shards.get("continue-on-error", False)
    assert not combine.get("continue-on-error", False)
    assert "coverage-combine" in jobs["release-gate"]["needs"]


def test_coverage_config_has_branch_and_subprocess_data_without_exclusions():
    config = (ROOT / ".coveragerc").read_text(encoding="utf-8")

    assert "branch = True" in config
    assert "relative_files = True" in config
    assert "patch = subprocess" in config
    assert "source = spacr" in config
    assert "omit" not in config
    assert "exclude_lines =\n" in config
    assert "partial_branches =\n" in config
