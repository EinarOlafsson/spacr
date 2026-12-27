"""Create microscopy masks and explore measured phenotypes in two dimensions.

WHAT IT IS FOR
==============
This landing page currently serves two spaCR tiles.  **Mask** runs
:func:`preprocess_generate_masks` to turn raw multichannel acquisitions into
preprocessed arrays and Cellpose masks for cells, nuclei, pathogens, and
organelles.  **Image UMAP** runs :func:`generate_image_umap` to reduce measured
single-object features, cluster them, and optionally place representative
image crops on the embedding.  The same module also exposes the timelapse-mask
entry point; the two main workflows remain independent, and UMAP does not
segment images.

WHAT IT NEEDS
=============
Mask generation needs one or more source folders, a filename metadata scheme
(``cellvoyager`` or an automatic/custom regex), zero-based channel indices for
the objects to segment, and suitable object diameters and model choices.  At
least one segmentation channel must be enabled.  Start with ``dry_run=True``
to validate paths, channels, models, and the planned writes without loading a
model or changing the project.

Image UMAP needs an existing ``measurements/measurements.db`` for every source,
the object tables and features to include, and reduction/clustering settings.
It embeds numeric measurements rather than raw pixels.  Thumbnail images come
from the measured ``png_list`` table when ``crop_source='png'`` or are cut from
``merged/*.npy`` on demand when ``crop_source='merged'``; the latter is useful
when measurement crops were not saved.

WHAT IT PRODUCES
================
A normal Mask run writes preprocessed stacks, object masks, overlays and
segmentation-QC artifacts, settings CSVs, counts in ``measurements.db``, and a
run manifest beneath the source tree; it normally returns ``None``.  A dry run
instead returns its preflight problem list.  Timelapse mask generation also
writes movies and masks relabelled with track identities.

Image UMAP returns an annotated DataFrame containing the two-dimensional
coordinates and ``cluster`` labels, or a Matplotlib figure when
``return_fig=True``.  Depending on the save and plotting settings, it also
writes the embedding, cluster views, representative-crop grids, feature
summaries, and the resolved settings alongside the project.

WHAT TO DO NEXT
===============
After Mask finishes, inspect overlays and segmentation-QC flags before running
:func:`spacr.measure.measure_crop`; inaccurate masks make every downstream
feature inaccurate.  After measurement, use Image UMAP to inspect phenotype
structure, colour by plate or condition to expose batch effects, and validate
clusters against their representative crops before treating them as biology.
Use the Mask tile for :func:`preprocess_generate_masks` and the Image UMAP tile
for :func:`generate_image_umap` until those tiles receive separate API pages.

Three conventions apply.  Channel numbers are zero-based and
diameters are pixels, so values copied from one magnification are not portable
without conversion.  The standard engine (``pipeline_style='v1'``) writes
each field to ``fov.ome.zarr`` (NGFF 0.6) with its masks as OME-Zarr labels
and the tables to the spaCR store; ``mask_image_format='npy'`` selects the
legacy ``stack/``, ``masks/`` and ``merged/*.npy`` folders, and
``pipeline_style='streaming_experimental'`` a single-object streaming engine
that writes ``merged/stack_<field>.npy``.  Finally, removing UMAP cluster noise
also removes those objects from the returned frame, keeping the table and the
visible embedding aligned rather than silently returning different samples.
"""

import os, torch, time, random
from .project_layout import reports_dir as _layout_reports_dir
from .project_layout import classic_dir as _layout_dir
from .project_layout import classic_project as _layout_project
from .project_layout import merged_dir as _layout_merged_dir

from . import _gc as gc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from .figure_sink import _show_if_interactive
try:
    from IPython.display import display
except Exception:
    def display(*args, **kwargs):
        """Discard display payloads when IPython's helper is unavailable."""
        pass
import warnings
import weakref

from .errors import RunLedger, raise_if_strict
from .tiff_io import _WATCH_OME_UNITS, _watch_square_um, _watch_um

from . import artifacts as artifact_status
from .runctx import run_context
from .plot import save_figure
from .object_roles import (ORGANELLE_ROLES, SEGMENTED_ROLES,
                           enabled_organelle_roles)

from .figures.style import figure_style, theme_target

warnings.filterwarnings("ignore", message="3D stack used, but stitch_threshold=0 and do_3D=False, so masks are made per plane only")

def _score_v2_masks(src, settings, object_type: str = "cell", *, strict=False):
    """Score the masks a v2 run just wrote, the way v1 scores its own.

    v1 reaches this through :func:`spacr.object._run_seg_qc`, which globs a
    `<object_type>_mask_stack` folder. v2 has no such folder -- its mask is a
    CHANNEL of `merged/stack_<field>.npy` -- so it goes through
    :func:`spacr._v1_v2_bridge.v2_mask_source`, which reads
    `channel_order.json` to find the plane and hands back one lazy reader per
    field. Both layouts then meet in the same scorecard, which is the point:
    `seg_qc` means the same thing whichever pipeline produced the masks.

    :param src: the plate folder handed to `run_v2`; `merged/` sits under it.
    :param strict: raise scoring errors and cancellation, for independent
        partitioned outputs. With False (the default) they are printed as
        "Segmentation QC skipped for <type>: ..." and None is returned.
    :returns: what :func:`spacr.seg_qc.run_segmentation_qc` returns, or None
        when QC is off, there are no masks to score, or scoring failed with
        ``strict`` False.
    :raises spacr.seg_qc.SegmentationQCFailed: whatever ``strict`` is, when
        ``seg_qc='stop'`` and the plate failed, so the V2 run ends as a v1
        run does in `_run_seg_qc`.
    """
    try:
        from .seg_qc import (SegmentationQCFailed, qc_mode,
                             run_segmentation_qc, thresholds_from_settings)
        from ._v1_v2_bridge import v2_mask_source
    except Exception as exc:                                 # noqa: BLE001
        if strict:
            raise
        print(f"Segmentation QC skipped for {object_type}: "
              f"{type(exc).__name__}: {exc}")
        return None

    try:
        mode = qc_mode(settings)
        if mode == 'off':
            return None

        merged = os.path.join(os.fspath(src), 'merged')
        source = v2_mask_source(merged, object_type)
        if not source:
            print(f"Segmentation QC found no {object_type} masks to score in "
                  f"{merged}: channel_order.json names none, so the stacks do "
                  f"not say which plane is a mask.")
            return None

        result = run_segmentation_qc(
            source,
            object_type=object_type,
            dst=os.fspath(src),
            mode=mode,
            thresholds=thresholds_from_settings(settings),
            verbose=bool(settings.get('verbose', True)),
        )
    except SegmentationQCFailed:
        raise
    except Exception as exc:                                 # noqa: BLE001
        if strict:
            raise
        print(f"Segmentation QC skipped for {object_type}: "
              f"{type(exc).__name__}: {exc}")
        return None

    if result is not None and result.get('mode') == 'flag':
        settings.setdefault('seg_qc_flags', {})[object_type] = result['flags']
    return result


def _overlay_candidates(merged_src):
    """The merged image stacks an overlay plot can draw, and nothing else.

    ``merged/`` also holds sidecar files -- ``.spacr_plane_layout.json``
    among them -- and handing one of those to
    :func:`spacr.plot.plot_image_mask_overlay` as an image fails that plot.
    Only ``.npy`` stacks are returned, which is also what the test-mode
    example count already counts, so the count and the list agree.

    :param merged_src: the ``merged`` folder of a plate.
    :returns: the ``.npy`` file names in that folder, in directory order,
        without dot-files such as a macOS ``._`` sidecar.
    """
    from .image_store import _is_merged_store, _list_fields
    from .io import _listdir_visible

    if _is_merged_store(merged_src):
        return _list_fields(merged_src)
    return [name for name in _listdir_visible(merged_src) if name.endswith('.npy')]


def _plot_merged_arrays(merged_src, settings, plot_arrays):
    """Draw random merged time-lapse frames, one channel per panel, from ``merged/`` or the project's image store.

    :param merged_src: the merged fields (:func:`_merged_source`).
    :param settings: the Mask settings.
    :param plot_arrays: :func:`spacr.plot.plot_arrays`, which reads ``merged/``.
    """
    from .cancellation import checkpoint as cancellation_checkpoint
    from .image_store import _is_merged_store, _read_field

    look = dict(figuresize=settings['figuresize'], cmap=settings['cmap'],
                normalize=settings['normalize'], q1=1, q2=99)
    if not _is_merged_store(merged_src):
        plot_arrays(src=merged_src, nr=settings['examples_to_plot'], **look)
        return
    from .plot import _plot_array_channels

    names = _overlay_candidates(merged_src)
    for name in random.sample(names, min(settings['examples_to_plot'], len(names))):
        cancellation_checkpoint()
        path = os.path.join(merged_src, name)
        print(f'Image path: {path}')
        frame = np.asarray(_read_field(path))
        _plot_array_channels(frame.max(axis=0) if frame.ndim == 4 else frame, **look)


def _fields_in_project_store(src, settings):
    """Keep a ``v2`` project's fields in ``images/fov.ome.zarr`` only.

    A ``v2`` project writes no ``.npy`` working files: ``mask_image_format``
    ``'npy'`` or ``'tiff'`` is run as ``'ome-zarr'`` there (stack, masks and
    merged fields in the store, :func:`spacr.image_store._merged_format`), and
    ``'tiff'`` still exports its TIFF copy from the store at the end. A
    ``v1`` project is unchanged.

    :param src: the project folder.
    :param settings: the run settings; ``mask_image_format`` is updated in place.
    :returns: the requested format, for the TIFF export.
    """
    from .image_store import _merged_format
    from .qt.i18n import tr

    requested = str(settings.get('mask_image_format') or 'ome-zarr').strip().lower()
    chosen = _merged_format(src, requested)
    if chosen != requested:
        print(tr("mask_image_format '{requested}' in a v2 project: the fields, channels and "
                 "masks go to images/fov.ome.zarr; no .npy files are written.",
                 requested=requested))
        settings['mask_image_format'] = chosen
    return requested


def _merged_source(src, image_format='ome-zarr'):
    """The merged fields of a plate folder: ``fov.ome.zarr`` or ``merged/`` (item 0aj).

    :param src: the plate folder.
    :param image_format: the run's merge format; ``'ome-zarr'`` reads the
        store when it holds fields, any other format ``merged/`` when it
        exists. Either falls back to the one that is there.
    :returns: the store or folder path.
    """
    from .image_store import merged_source

    return merged_source(src, image_format)


def _settle_run_originals(src, settings, merge_format, source_plate=None):
    """Move or delete the run's original images once their fields are verified (item 0aj).

    With fov.ome.zarr, each field's originals go to ``orig/``
    (``keep_original_images``, the default) or are deleted, only after the
    field is committed and every plane is verified against them
    (:func:`spacr.image_store._settle_originals`). A run that wrote no store
    (``npy``/``tiff``, timelapse, or a folder the store cannot hold) sets
    its originals aside in ``orig/`` as before, and the end-of-run cleanup
    applies ``keep_original_images`` there. A run that ingested raw
    volumes (``stack/.spacr_volume_ingest.json``, native z-stacks) never set
    its originals aside, so they stay where they are, as before.

    A stored field that does not match its originals is named in a
    warning, and those originals are left where they are.
    """
    from .image_store import _image_entries, _merged_store_path, _settle_originals
    from .io import _keep_originals, _store_settles_originals
    from .qt.i18n import tr

    if not _store_settles_originals(settings):
        return None
    if not _image_entries(_merged_store_path(src)) or merge_format != 'ome-zarr':
        if os.path.exists(os.path.join(_layout_dir(src, 'stack'), '.spacr_volume_ingest.json')):
            return None
        from .io import _RAW_IMAGE_SUFFIXES, _raw_image_names
        from .image_store import _move_without_overwrite
        orig = _layout_dir(src, 'orig')
        for name in _raw_image_names(src, _RAW_IMAGE_SUFFIXES):
            _move_without_overwrite(os.path.join(src, name), os.path.join(orig, name))
        return None
    report = _settle_originals(src, keep=_keep_originals(settings), settings=settings,
                               source_plate=source_plate)
    if report['problems']:
        print('WARNING: ' + tr(
            "Original images were left where they are, because these fields do not "
            "match them in fov.ome.zarr: {problems}.",
            problems='; '.join(report['problems'][:5])))
    return report


def _cells_from_nuclei(mask_src, settings):
    """Grow Make Masks' cell masks from the nuclei when there is no cell stain (item 910, alpha).

    Runs :func:`spacr.host_pathogen.write_nucleus_territories` when
    ``cell_channel`` is None, ``nucleus_channel`` is set and
    ``cell_from_nucleus_expand_px`` is above 0; a time-lapse run is left
    alone and says so.

    :param mask_src: the run's ``masks`` folder.
    :param settings: the Make Masks settings.
    :returns: the mask-folder override for the merge (``{'nucleus': the
        kept nuclei}``), or ``{}`` when no territories were grown.
    """
    if (settings.get('cell_channel') is not None
            or settings.get('nucleus_channel') is None
            or int(settings.get('cell_from_nucleus_expand_px') or 0) <= 0):
        return {}
    if settings.get('timelapse'):
        print('cell_from_nucleus_expand_px is not applied to time-lapse runs; '
              'no cell masks were grown from the nuclei.')
        return {}
    from .host_pathogen import write_nucleus_territories

    _, seed_folder, n_fields = write_nucleus_territories(
        mask_src, settings['cell_from_nucleus_expand_px'],
        settings.get('cell_from_nucleus_min_nucleus_size', 250))
    print(f'Cell masks of {n_fields} fields are nucleus territories (each nucleus grown by '
          f'up to {settings["cell_from_nucleus_expand_px"]} px), not cell outlines.')
    return {'nucleus': seed_folder}



def _mask_role_pending(settings, src, folder):
    """Always validate saved replay inputs; fresh runs keep ordinary completion checks."""
    from .run_journal import _resolved_parameters
    from .utils import check_mask_folder

    return (_resolved_parameters(settings).replay
            or check_mask_folder(src, folder, resume=settings.get('resume', False)))


def _choose_mask_fields(src, mask_src, settings):
    """Limit the masks of a run to the fields its ``fields`` setting names (item 1244).

    The other fields join the excluded fields of the run, so no role segments
    them and their masks and merged fields stay as they are. The named fields
    lose the working masks an earlier run left, unless ``resume`` is on, and
    are segmented again.

    :param src: the plate folder.
    :param mask_src: the ``masks`` folder of the run.
    :param settings: the run settings; ``image_qc_excluded_fields`` is extended.
    :returns: the field file names to merge, or None for every field.
    :raises ValueError: when no field of the plate matches.
    """
    from .image_store import _remove_masks, _stack_names
    from .io import select_fields

    asked = settings.get('fields')
    names = _stack_names(_layout_dir(src, 'stack'))
    chosen = set(select_fields(names, asked))
    if len(chosen) == len(names) and not asked:
        return None
    if not chosen:
        raise ValueError(f'fields={asked!r} matches none of the {len(names)} field(s) of {src}.')
    rejected = set(settings.get('image_qc_excluded_fields') or ())
    settings['image_qc_excluded_fields'] = sorted(rejected | (set(names) - chosen))
    if not settings.get('resume', False):
        for role in SEGMENTED_ROLES:
            if settings.get(f'{role}_channel') is not None:
                _remove_masks(os.path.join(mask_src, f'{role}_mask_stack'),
                              chosen - rejected)
    print(f'fields={asked!r}: masks are made for {len(chosen)} of {len(names)} field(s); '
          f'the other fields are left as they are.')
    return chosen


def _run_masks_batch_first(mask_src, src, settings, files_processed, files_to_process):
    """Run the cell, nucleus and pathogen masks batch by batch when the batches come from a plan.

    Each normalised batch is built once, kept in GPU memory, and segmented for
    every role before the next batch is built (item 987b). Runs whose
    ``masks`` folder holds archives, and runs whose roles feed each other
    through the QC flags, keep the role-by-role loop.

    :param mask_src: the run's ``masks`` folder.
    :param src: the plate folder.
    :param settings: the run settings.
    :param files_processed: roles finished so far, for progress.
    :param files_to_process: roles in the run, for progress.
    :returns: the roles it segmented (empty when it did nothing).
    """
    from ._mask_batches import _batch_paths, _batch_first, _read_plan
    from ._mask_workers import _roles_may_overlap, _sampled_ordinary_masks, _settings_after_role
    from .io import _listdir_visible
    from .utils import check_mask_folder
    from .object import _note_the_diameter, _run_seg_qc, generate_cellpose_masks_sam
    from .cancellation import checkpoint as cancellation_checkpoint
    from .run_journal import _resolved_parameters

    if _read_plan(mask_src) is None or not _roles_may_overlap(settings):
        return []
    if os.path.isdir(mask_src) and any(name.endswith('.npz')
                                       for name in _listdir_visible(mask_src)):
        return []
    roles = []
    for role in ('cell', 'nucleus', 'pathogen'):
        if settings.get(f'{role}_channel') is None:
            continue
        cancellation_checkpoint()
        if _mask_role_pending(settings, src, f'{role}_mask_stack'):
            roles.append(role)
    if not roles:
        return []
    _resolved_parameters(settings)
    for role in roles:
        _note_the_diameter(settings, role)
    paths = _batch_paths(mask_src, _listdir_visible)

    def run_role(role, path):
        """Segment one role on one resident batch; its QC runs after every batch."""
        cancellation_checkpoint()
        generate_cellpose_masks_sam(mask_src, dict(settings), role, batch_paths=[path],
                                    run_qc=False)

    print(f'Batch-first masks: {len(paths)} batch(es), roles {", ".join(roles)}; '
          'each batch is built once and kept in GPU memory for every role.')
    with _sampled_ordinary_masks(mask_src, '+'.join(roles)):
        _batch_first(mask_src, paths, roles, run_role, settings=settings)
    _settings_after_role(settings, mask_src)
    for role in roles:
        _run_seg_qc(mask_src, settings, role)
    return roles


def _save_resolved_mask_settings(settings, source):
    """Save effective values against the plate input, never the transient masks folder."""
    from .run_journal import _publish_resolved_settings
    from .utils import save_settings

    snapshot = dict(settings, src=source)
    if settings.get('_batch_size_request') == 'auto_vram':
        snapshot['batch_size'] = settings['_batch_size_request']
    _publish_resolved_settings(snapshot)
    save_settings(snapshot, name='gen_mask_settings')


def _report_mask_tiles(mask_src):
    """Report the tile batch the masks of a plate were made at, earlier runs included.

    Read from ``segmentation_batches.jsonl`` in the plate folder. One line
    per object type is printed, a warning when its fields were made with
    different tile batches, and the summary goes into the run manifest.

    :param mask_src: the ``masks`` folder.
    :returns: the summary per object type (:func:`spacr._mask_batches._tile_summary`).
    """
    from ._mask_batches import _read_field_tiles, _tile_summary, _tile_summary_lines
    from .image_store import _mask_exists
    from .io import _normalized_npz_field_ids
    from .run_journal import _record_tile_batches

    plate = _layout_project(mask_src)
    records = _read_field_tiles(plate)
    if not records:
        return {}
    try:
        names = _normalized_npz_field_ids(mask_src)
    except (OSError, ValueError):
        names = tuple(records)
    summary = {}
    for kind in dict.fromkeys(kind for masks in records.values() for kind in masks):
        folder = os.path.join(mask_src, f'{kind}_mask_stack')
        held = [name for name in names if kind in records.get(name, {})
                or _mask_exists(os.path.join(folder, f'{name}.npy'))]
        summary.update(_tile_summary(records, held, (kind,)))
    summary = {kind: entry for kind, entry in summary.items() if entry['batches']}
    for line in _tile_summary_lines(os.path.basename(plate), summary):
        print(line)
    _record_tile_batches(plate, summary)
    return summary


def _prepare_mask_batch_plan(mask_src, settings):
    """Calibrate the loaded real model before fixing any field normalization cohort."""
    from functools import partial
    from . import _mask_batches as batches
    from .io import _normalize_img_batch
    from .object import (_mask_calibration_setup, _mask_probe_eval,
                         _restore_mask_calibration, _validate_mask_batch_draw)

    batches._legacy_batch_size(settings)
    plan = batches._read_plan(mask_src)
    if plan is None or plan.get('archive_equivalent'):
        return plan
    active = (settings['_batch_size_request'] == batches._AUTO_VRAM
              or batches._wants_auto_tiles(settings))
    if active:
        restored = _restore_mask_calibration(settings, plan)
        names = [name for batch in plan['batches'] for name in batch['fields']]
        _validate_mask_batch_draw(settings, names)
        if not restored and batches._needs_calibration(mask_src, settings):
            names = [name for batch in plan['batches'] for name in batch['fields']]
            from .image_store import _read_stack
            first = _read_stack(os.path.normpath(os.path.join(
                mask_src, plan['stack_dir'], names[0])))
            normalized = _normalize_img_batch(
                first[None], plan['channels'], np.dtype(plan['save_dtype']), dict(settings))
            resident = normalized[..., plan['channels']]
            model, inputs, options, site = _mask_calibration_setup(
                resident, settings, mask_src, names[0])

            settings['_mask_calibration'] = batches._calibrate(
                model, inputs, settings, site=site, evaluate=partial(_mask_probe_eval, model, inputs, settings, site, options),
                per_field=resident[0].nbytes)
    plan = batches._resolve_plan(mask_src, settings)
    if active:
        names = [name for batch in plan['batches'] for name in batch['fields']]
        order = batches._order_sha256(names)
        settings['_mask_batch_membership'] = {
            os.path.splitext(name)[0]: dict(batch=i, position=j, size=len(batch['fields']),
                                           order_sha256=order)
            for i, batch in enumerate(plan['batches']) for j, name in enumerate(batch['fields'])}
        plan['_runtime_settings'] = settings
    return plan


def _streaming_batch_fields(batch_size):
    """How many fields the streaming engine loads per batch.

    :param batch_size: the ``batch_size`` setting.
    :returns: a positive number as it is, and 8 for ``'auto_vram'``, 0 or blank.
    """
    try:
        return max(0, int(batch_size)) or 8
    except (TypeError, ValueError):
        return 8


def preprocess_generate_masks(settings):
    """Turn a folder of raw microscopy images into per-channel Cellpose masks ready for :func:`spacr.measure.measure_crop`.

    Given a source folder ``src`` of multi-channel images, this pipeline (1)
    optionally consolidates inputs from nested folders, (2) renames files to
    the Yokogawa layout used downstream, (3) preprocesses per-channel arrays,
    (4) generates masks for cell / nucleus / pathogen / organelle channels
    via Cellpose (SAM variant), (5) optionally reconciles the cell mask
    against nuclei + pathogen overlays, and (6) writes overlay plots and a
    ``gen_mask_settings.csv`` next to the outputs.

    :param settings: Settings dict; canonicalized via
        :func:`spacr.settings.set_default_settings_preprocess_generate_masks`.
        Must include ``src`` and at least one of ``cell_channel``,
        ``nucleus_channel``, ``pathogen_channel``, or ``organelle_channel``.
        Key entries the function reads:

        - ``src`` (str or list of str) — image folder(s) to process.
        - ``metadata_type`` — ``'cellvoyager'`` or ``'auto'`` (uses
          ``custom_regex`` when set).
        - ``cell_channel`` / ``nucleus_channel`` / ``pathogen_channel`` /
          ``organelle_channel`` — 0-based channel indices; ``None`` skips.
        - ``cell_diameter`` / ``nucleus_diameter`` / ``pathogen_diameter``
          — Cellpose object diameters in pixels.
        - ``pathogen_model`` — path to a Cellpose-SAM checkpoint to segment
          pathogens with, instead of stock ``cpsam``. The pre-SAM
          ``toxo_pv_lumen`` / ``toxo_cyto`` names are gone and resolve to
          ``cpsam``; a path to a fine-tuned checkpoint is used, and a path
          that does not exist stops the run instead of falling back to
          stock weights.
        - ``consolidate`` — copy nested images into ``src/consolidated``
          before processing.
        - ``preprocess`` / ``masks`` — toggle the two pipeline halves.
        - ``adjust_cells`` — reconcile cell masks against nuclei+pathogen.
        - ``timelapse`` — enable trackpy linking; forces
          ``randomize=False``.
        - ``motility_analysis`` — when timelapse is enabled, analyze the
          completed merged frames once per plate, rebuilding measurements
          from the current masks rather than reusing an older assay table.
        - ``robustness_report`` — after the masks exist, re-segment a few
          sampled fields over a small grid of diameters, thresholds and
          contrast enhancement and write a stability report per object to
          ``qc/segmentation_robustness_<object>.csv``, flagging the settings
          the results are fragile to.
        - ``dry_run`` — validate only: inspect the input folders, print the
          preflight report and plan and return, without writing anything or
          loading a model.
        - ``watch_folder`` — keep watching ``src`` and analyse each field as
          its files arrive and stop changing, with ``watch_pipeline``,
          ``watch_measure_settings``, ``watch_settle_seconds``,
          ``watch_poll_seconds`` and ``watch_idle_minutes``. Results gather
          in ``src/spacr_watch``, and a record there lets a restarted watch
          skip the fields already analysed. ``watch_normalization_pool='fixed_map'``
          instead waits for the entire declared static acquisition and retains
          the ordinary batch recipe's shared normalization and padding.
        - ``microscope_feedback`` — during a ``watch_folder`` run with
          ``watch_pipeline='mask_measure'``, send the objects matching
          ``microscope_event_query`` back to the microscope named by
          ``microscope_driver`` to be imaged again, at stage positions
          worked out from ``microscope_positions`` and
          ``microscope_stage_transform``.
        - ``src`` may also be a cloud address (``s3://``, ``gs://``,
          ``az://``, ``https://``). An OME-Zarr plate there has only the
          wells, fields and pyramid level named by ``cloud_wells``,
          ``cloud_fields`` and ``cloud_level`` fetched, as TIFFs, into a
          folder under ``cloud_cache``, and the run analyses that folder; a
          cloud folder of images is mirrored there instead. Credentials come
          from the standard places, chosen with ``cloud_anonymous``,
          ``cloud_profile`` and ``cloud_endpoint``, and ``cloud_results``
          copies the measurements folder back to cloud storage.
        - ``save``, ``plot``, ``verbose``, ``test_mode``, ``n_jobs``.

    :returns: ``None`` on a normal run, having written masks, overlays,
        ``measurements.db`` counts and settings CSVs into subfolders of
        ``src``. When ``dry_run`` is set, returns instead the list of
        problems from :func:`spacr.validate.run_preflight`. When
        ``watch_folder`` is set, returns a dict naming the fields analysed,
        failed and never completed when the watch ends. Calibrated V2
        segmentation instead writes a separate dataset with nonquantitative
        aligned display planes and reference-canvas masks; original raw
        channels are unchanged and Measure refuses those calibrated outputs.
        Optional ``unmix_matrix_file`` supplies an explicit normalized camera-
        signal matrix for the calibrated single-plate 2D cell V2 route, instead
        of control estimation. Its acquisition compatibility is an unverified
        user assertion; its exact matrix and calibration binding are recorded.
        ``unmix_partition_plates=True`` instead partitions a mixed source into
        independent calibrated cell-only 2D V2 datasets, using complete
        same-plate controls and ``unmix_plate_calibrations``. That JSON maps
        every exact plate ID to ``calibration_file``, ``pixel_size_um`` [Y,X],
        ``source_context`` {plate,time,z} and ``acquisition_compatibility``
        set to ``user_asserts_same_channel_gains_exposures_and_linear_response``.
        Relative calibration paths resolve from the original source folder.
        Optical applicability and within-plate acquisition compatibility are
        unverified user assertions; cross-plate intensity comparability is not
        established. Global calibration/spacing and direct matrices conflict.
        Directory-relative, no-follow and nonblocking descriptor access must
        be supported by the host; unsupported hosts refuse this opt-in route.
        The nonquantitative collection records separate child roots and honest
        partial completion; completed children survive a later error or cancel.
        QC runs independently on each child after all segmentations succeed,
        in report/off mode only. Original files and field identities persist.
    :raises ValueError: if ``src`` is missing or of the wrong type, or no
        segmentation channel is defined.

    Example:
        .. code-block:: python

            from spacr.core import preprocess_generate_masks
            settings = {
                'src': '/data/plate01',
                'cell_channel': 0, 'nucleus_channel': 1, 'pathogen_channel': 2,
                'cell_diameter': 60, 'nucleus_diameter': 20, 'pathogen_diameter': 8,
                'magnification': 20, 'plot': True,
            }
            preprocess_generate_masks(settings)

    See Also:
        :func:`spacr.io.preprocess_img_data` — the preprocessing half only.
        :func:`spacr.measure.measure_crop` — downstream feature extraction.

    Mask writes which object sits in which as its own table in the project's
    spaCR store (``measurements/``). That table is built from Measure's object
    tables, so before Measure has run there are none, and that is not a failure.
    """
    from .psf_pipeline import (_validate_unmix_plate_scope,
                               _validate_unmix_matrix_scope)
    from .settings import pipeline_style as _pipeline_style

    streaming = _pipeline_style(settings) == 'streaming_experimental'
    streaming_scope = streaming and not any(
        _watch_truthy(settings.get(key, False))
        for key in ('watch_folder', 'timelapse', 'z_stack', 't_stack'))
    _validate_unmix_plate_scope(settings, allow_per_plate=streaming_scope,
                                allow_partition=streaming_scope)
    _validate_unmix_matrix_scope(settings, allow_matrix=streaming_scope)
    if settings.get('dry_run', False):
        from .validate import run_preflight
        return run_preflight(settings, 'mask')
    from .project_layout import requested as _requested_layout, start as _start_layout

    if _requested_layout(settings) != 'v1':
        for _project in (settings['src'] if isinstance(settings.get('src'), list)
                         else [settings.get('src')]):
            if _project and os.path.isdir(str(_project)):
                _start_layout(str(_project), settings)

    from .object import (_eval_diameter, generate_organelle_masks_sam,
                         generate_cellpose_masks_sam)
    from .io import (preprocess_img_data, _load_and_concatenate_arrays,
                     _normalized_npz_field_ids, convert_to_yokogawa,
                     convert_separate_files_to_yokogawa, _listdir_visible,
                     _check_archives_without_preprocessing)
    from .plot import plot_image_mask_overlay, plot_arrays
    from .utils import _pivot_counts_table, check_mask_folder, adjust_cell_masks, print_progress, save_settings, format_path_for_system, normalize_src_path, generate_image_path_map, copy_images_to_consolidated, reset_cellpose_model_reports
    from .settings import set_default_settings_preprocess_generate_masks, _set_organelle_defaults
    from .qt.mask_engine import object_filter_area_floor
    from .cancellation import checkpoint as cancellation_checkpoint
    from .run_journal import _resolved_parameters
    from copy import deepcopy

    from .qt.i18n import tr

    reset_cellpose_model_reports()

    if 'src' in settings:
        if not isinstance(settings['src'], (str, list)):
            raise ValueError(tr(
                    'src must be a string or a list of strings. Choose a source '
                    'folder in Mask, or supply src as a folder path or list of folder'
                    ' paths.'))
    else:
        raise ValueError(tr(
                'src is a required parameter. Choose a source image folder before'
                ' starting Mask.'))

    settings['src'] = normalize_src_path(settings['src'])

    raw_left_out = {}
    if not settings.get('dry_run', False):
        from .raw_integrity import _reading_files, raw_exclusions, raw_files_in
        from .resource_log import _user_workers
        from .settings import _default_worker_count
        _readers = _user_workers(settings.get('n_jobs'), lambda: _default_worker_count(reserve=4))
        for _folder in (settings['src'] if isinstance(settings['src'], list)
                        else [settings['src']]):
            if isinstance(_folder, str) and os.path.isdir(_folder):
                with _reading_files(_readers):
                    raw_left_out.update(raw_exclusions(raw_files_in(_folder)))
        if raw_left_out:
            print(f'{len(raw_left_out)} raw file(s) are damaged or partly downloaded; '
                  f'their fields are left out and listed in the run record: '
                  + '; '.join(f"{hit['path']} ({hit['kind']}: {hit['reason']})"
                              for hit in list(raw_left_out.values())[:5]))

    from .ome_zarr import _needs_cloud_run, _run_with_cloud_sources
    if _needs_cloud_run(settings):
        _validate_unmix_plate_scope(settings)
        _validate_unmix_matrix_scope(settings)
        return _run_with_cloud_sources(preprocess_generate_masks, settings, 'mask')

    if _watch_truthy(settings.get('watch_folder', False)):
        return _watch_folder_and_analyse(settings)

    if streaming:
        if settings.get('unmix_calibration') and settings.get('export_vvvv', False):
            from .qt.i18n import tr

            raise ValueError(tr("Calibrated batch segmentation does not support VVVV export; its aligned display output is not quantitative data."))
        settings = set_default_settings_preprocess_generate_masks(settings)
        if settings.get('mask_gpu_indices'):
            print('mask_gpu_indices applies to the standard v1 engine; this streaming_experimental run segments on one device.')
        settings = _set_organelle_defaults(settings)
        from .pipeline_v2 import run_v2
        from ._v1_v2_bridge import (
            v2_channels_from_settings, report_disk_savings,
        )
        from .object import _note_the_diameter
        from .object_settings_table import _default_diameter_of

        _note_the_diameter(settings, 'cell')
        srcs = settings['src'] if isinstance(settings['src'], list) \
                                else [settings['src']]
        requested_settings = deepcopy(settings)
        for src in srcs:
            settings = deepcopy(requested_settings)
            settings['src'] = src
            _resolved_parameters(settings).source_root = src
            channels, channel_names = v2_channels_from_settings(settings)
            cell_index = (
                channel_names.index('cell') if 'cell' in channel_names else 0
            )
            cellpose_channels = [cell_index]
            if 'nucleus' in channel_names:
                cellpose_channels.append(channel_names.index('nucleus'))
            result = run_v2(
                src,
                channels=channels,
                channel_names=channel_names,
                model_name=settings.get('cell_model_name', 'cpsam'),
                channels_for_cellpose=tuple(cellpose_channels),
                diameter=_eval_diameter(
                    settings.get('cell_diameter'), 'cell',
                    _default_diameter_of(settings, 'cell')),
                batch_fields=_streaming_batch_fields(settings.get('batch_size')),
                metadata_type=settings.get('metadata_type', 'auto'),
                custom_regex=settings.get('custom_regex'),
                cellprob_threshold=float(settings.get('cell_cellprob_threshold', 0.0)),
                flow_threshold=float(settings.get('cell_flow_threshold', 0.4)),
                min_size=object_filter_area_floor(settings, 'cell'),
                resample=True,
                postprocess_settings=settings,
                object_type='cell',
                illumination_settings=settings,
            )
            if result.get('partitioned', False):
                from copy import deepcopy
                from .cancellation import PipelineCancelled
                from .pipeline_v2 import _record_partition_qc
                from .seg_qc import qc_mode

                qc_states = []
                try:
                    _record_partition_qc(result, None, 'running')
                    for child in result['plate_results']:
                        cancellation_checkpoint()
                        child_settings = deepcopy(child['settings'])
                        child_settings['src'] = child['output_root']
                        if qc_mode(child_settings) == 'off':
                            _record_partition_qc(result, child, 'off')
                            qc_states.append('off')
                            continue
                        _record_partition_qc(result, child, 'running')
                        try:
                            score = _score_v2_masks(child['output_root'], child_settings,
                                                    object_type='cell', strict=True)
                        except BaseException as exc:
                            status = 'cancelled' if isinstance(exc, PipelineCancelled) else 'failed'
                            try:
                                _record_partition_qc(result, child, status, error=exc)
                            except Exception as status_error:
                                note = getattr(exc, 'add_note', None)
                                if callable(note):
                                    note(str(status_error))
                            raise
                        status = 'complete' if score is not None else 'skipped'
                        _record_partition_qc(result, child, status)
                        qc_states.append(status)
                    cancellation_checkpoint()
                    status = ('skipped' if 'skipped' in qc_states else
                              'off' if all(state == 'off' for state in qc_states) else 'complete')
                    _record_partition_qc(result, None, status)
                except BaseException as exc:
                    status = 'cancelled' if isinstance(exc, PipelineCancelled) else 'failed'
                    try:
                        _record_partition_qc(result, None, status, error=exc)
                    except Exception as status_error:
                        note = getattr(exc, 'add_note', None)
                        if callable(note):
                            note(str(status_error))
                    raise
                continue
            _save_resolved_mask_settings(settings, src)
            output_root = result.get('output_root', src)
            if 'output_root' in result:
                from .qt.i18n import tr

                print(tr("Calibrated segmentation saved nonquantitative display outputs to {path}; quantitative Measure is not supported.").format(path=output_root))
            if 'output_root' not in result:
                report_disk_savings(output_root, result['stacks'])
            _score_v2_masks(output_root, settings, object_type='cell')
            if settings.get('export_vvvv', False):
                from .io import _export_vvvv_merged
                _export_vvvv_merged(output_root)
        return
    
    if settings.get('consolidate', False):
        sources = (settings['src'] if isinstance(settings['src'], list)
                   else [settings['src']])
        consolidated_sources = []
        for source in sources:
            image_map = generate_image_path_map(source)
            copy_images_to_consolidated(image_map, source)
            consolidated_sources.append(_layout_dir(source, 'consolidated'))
        settings['src'] = consolidated_sources

    if isinstance(settings['src'], str):
        settings['src'] = [settings['src']]

    from .io import _plate_sources, _well_name_refusal
    checked = set_default_settings_preprocess_generate_masks(deepcopy(settings))
    settings['src'] = _plate_sources(settings['src'], checked)
    for source_folder in settings['src']:
        refusal = _well_name_refusal(format_path_for_system(source_folder), checked)
        if refusal:
            print(f'Error: {refusal}')
            raise ValueError(refusal)

    source_folders = settings['src']
    caller_settings = settings
    requested_settings = deepcopy(settings)
    ledger = RunLedger('preprocess_generate_masks')
    module_key = 'timelapse' if settings.get('timelapse') else 'mask'
    from ._mask_workers import _MaskWorkerPool
    from .object import _mask_model_session, _release_calibration_model

    with run_context(module_key, settings, ledger=ledger) as run, _MaskWorkerPool() as mask_pool, _mask_model_session(settings):
        for folder_index, source_folder in enumerate(source_folders):
            settings = (caller_settings if folder_index == 0
                        else deepcopy(requested_settings))
            _resolved_parameters(settings).source_root = format_path_for_system(source_folder)
            for attempt in run.policy.attempts_for(source_folder,
                                                   stage='plate'):
                with attempt:
                    cancellation_checkpoint()

                    print(f'Processing folder: {source_folder}')

                    source_folder = format_path_for_system(source_folder)
                    settings['src'] = source_folder
                    src = source_folder
                    settings = set_default_settings_preprocess_generate_masks(settings)

                    settings = _set_organelle_defaults(settings)
                    export_format = _fields_in_project_store(src, settings)

                    if settings['metadata_type'] == 'auto':
                        if settings['custom_regex'] != None:
                            try:
                                print(f"using regex: {settings['custom_regex']}")
                                convert_separate_files_to_yokogawa(folder=source_folder, regex=settings['custom_regex'])
                            except Exception as e:
                                refusal = (
                                    f"Could not convert {source_folder} with custom_regex "
                                    f"{settings['custom_regex']!r}: {type(e).__name__}: {str(e).rstrip('.')}. "
                                    f"spaCR did not fall back to converting without the regex: "
                                    f"that conversion gives each file the next free well in file "
                                    f"order and ignores the wells the file names carry, so it would "
                                    f"have relabelled the plate's wells. Correct the file or the "
                                    f"regex and run again. Clearing custom_regex to have spaCR "
                                    f"number the wells itself (rename_log.csv then records which "
                                    f"file became which well) is only safe once the plate*_*.tif "
                                    f"files this attempt already wrote are moved out of "
                                    f"{source_folder}. Automatic conversion now refuses folders "
                                    f"with converted images to prevent overwrites or changed "
                                    f"well assignments. A separate folder containing only the "
                                    f"original inputs is the safest place to retry.")
                                print(f'Error: {refusal}')
                                ledger.record_failure(source_folder,
                                                      stage='convert_metadata', exc=e)
                                ledger.finalize()
                                raise_if_strict(refusal, exc=e, settings=settings)
                                return
                        else:
                            try:
                                convert_to_yokogawa(folder=source_folder)
                            except Exception as e:
                                print(f"Error: Tried to convert image files and image file name metadata without regex but failed.")
                                print(f'Error: {e}')
                                ledger.record_failure(source_folder,
                                                      stage='convert_metadata', exc=e)
                                ledger.finalize()
                                raise_if_strict(
                                    f"Could not apply Yokogawa naming to {source_folder}; "
                                    f"nothing downstream can run on this folder.",
                                    exc=e, settings=settings)
                                return

                    if all(settings.get(f'{role}_channel') is None
                           for role in SEGMENTED_ROLES):
                        print('Error: At least one of the registered object channels must be defined')
                        raise_if_strict(
                            'At least one registered *_channel (for example '
                            'cell_channel or organelle_channel) must be set; '
                            'no masks can be generated.', settings=settings)
                        return

                    save_settings(settings, name='gen_mask_settings')
                    from .object_settings_table import _blank_diameter_note
                    diameter_note = _blank_diameter_note(settings)
                    if diameter_note:
                        print(diameter_note)

                    if settings['timelapse']:
                        settings['randomize'] = False

                    if settings['preprocess']:
                        if not settings['masks']:
                            print(f'WARNING: channels for mask generation are defined when preprocess = True')

                    if settings['verbose']:
                        from .utils import pretty_print_settings
                        pretty_print_settings(settings, title="Mask Generation Settings")

                    if settings['test_mode']:
                        print(f'Starting Test mode ...')

                    from ._mask_workers import _parallel_mask_plan
                    gpu_plan = _parallel_mask_plan(settings)

                    if settings['preprocess']:
                        from .io import _ORIGINALS_WAIT
                        from .raw_integrity import leaving_out
                        wait = _ORIGINALS_WAIT.set(bool(settings['masks']))
                        try:
                            with leaving_out(raw_left_out):
                                settings, src = preprocess_img_data(settings)
                        finally:
                            _ORIGINALS_WAIT.reset(wait)
                        _save_resolved_mask_settings(settings, source_folder)

                    organelle_roles = enabled_organelle_roles(settings)
                    files_to_process = sum([
                        settings['cell_channel'] is not None,
                        settings['nucleus_channel'] is not None,
                        settings['pathogen_channel'] is not None,
                    ]) + len(organelle_roles)
                    files_processed = 0

                    if settings['masks']:
                        mask_src = _layout_dir(src, 'masks')
                        from .image_store import _mask_run_dir
                        if _mask_run_dir(mask_src) == mask_src:
                            os.makedirs(mask_src, exist_ok=True)

                        _prepare_mask_batch_plan(mask_src, settings)
                        _check_archives_without_preprocessing(src, settings=settings)
                        if not settings['preprocess']:
                            from .psf_pipeline import (
                                validate_psf_resume, _record_path,
                                processing_requested)
                            if (processing_requested(settings) or
                                    _record_path(src).exists()):
                                psf_channels = list(dict.fromkeys(
                                    int(settings[f'{role}_channel'])
                                    for role in ('nucleus', 'cell', 'pathogen',
                                                 *ORGANELLE_ROLES)
                                    if settings.get(f'{role}_channel') is not None))
                                validate_psf_resume(
                                    settings, src, psf_channels,
                                    expected_fields=_normalized_npz_field_ids(mask_src))

                        from .image_quality import screen_fields
                        quality_paths = None
                        if settings.get('image_qc_mode', 'off') != 'off':
                            quality_paths = [os.path.join(_layout_dir(src, 'stack'), field + '.npy')
                                             for field in _normalized_npz_field_ids(mask_src)]
                        settings['image_qc_excluded_fields'] = screen_fields(src, settings, quality_paths)
                        if quality_paths and len(settings['image_qc_excluded_fields']) == len(quality_paths):
                            print('All fields were excluded by the saved image-quality policy; no masks generated.')
                            break

                        chosen_fields = _choose_mask_fields(src, mask_src, settings)
                        if not _resolved_parameters(settings).replay:
                            from ._mask_batches import _match_role_settings
                            _match_role_settings(
                                mask_src, settings,
                                [role for role in ('cell', 'nucleus', 'pathogen', *organelle_roles)
                                 if settings.get(f'{role}_channel') is not None],
                                redraw=gpu_plan is None)

                        if (not settings['preprocess'] and
                                settings.get('illumination_correction', False)):
                            from .illumination import (
                                load_segmentation_illumination_resume,
                            )
                            load_segmentation_illumination_resume(
                                settings,
                                provenance_path=os.path.join(
                                    _layout_dir(src, 'illumination'),
                                    'segmentation_application.json'),
                                pipeline_style='v1',
                                expected_fields=(
                                    _normalized_npz_field_ids(mask_src)),
                                verbose=settings.get('verbose', True),
                            )

                        parallel_roles = []
                        for parallel_role in (('cell', 'nucleus', 'pathogen')
                                              if gpu_plan is not None else ()):
                            if settings[f'{parallel_role}_channel'] is None:
                                continue
                            cancellation_checkpoint()
                            if _mask_role_pending(settings, src, f'{parallel_role}_mask_stack'):
                                from .object import _note_the_diameter
                                _note_the_diameter(settings, parallel_role)
                                parallel_roles.append(parallel_role)
                        if parallel_roles:
                            _release_calibration_model()
                            from ._mask_workers import _generate_roles_in_parallel
                            role_seconds = _generate_roles_in_parallel(
                                mask_src, settings, parallel_roles, gpu_plan, pool=mask_pool)
                            for parallel_role in parallel_roles:
                                files_processed += 1
                                print_progress(files_processed, files_to_process, n_jobs=1,
                                               time_ls=[role_seconds[parallel_role]],
                                               batch_size=None,
                                               operation_type=f'{parallel_role}_mask_gen')

                        batch_first_roles = set()
                        if gpu_plan is None:
                            batch_first_roles = _run_masks_batch_first(
                                mask_src, src, settings, files_processed, files_to_process)
                            for done_role in batch_first_roles:
                                files_processed += 1
                                print_progress(files_processed, files_to_process, n_jobs=1,
                                               time_ls=[0.0], batch_size=None,
                                               operation_type=f'{done_role}_mask_gen')

                        if gpu_plan is None and settings['cell_channel'] != None and 'cell' not in batch_first_roles:
                            cancellation_checkpoint()
                            time_ls=[]
                            if _mask_role_pending(settings, src, 'cell_mask_stack'):
                                start = time.time()
                                from ._mask_workers import _sampled_ordinary_masks
                                with _sampled_ordinary_masks(mask_src, 'cell'):
                                    generate_cellpose_masks_sam(
                                        mask_src, settings, 'cell',
                                        progress_share=(files_processed, files_to_process))
                                stop = time.time()
                                duration = (stop - start)
                                time_ls.append(duration)
                                files_processed += 1
                                print_progress(files_processed, files_to_process, n_jobs=1, time_ls=time_ls, batch_size=None, operation_type=f'cell_mask_gen')

                        if gpu_plan is None and settings['nucleus_channel'] != None and 'nucleus' not in batch_first_roles:
                            cancellation_checkpoint()
                            time_ls=[]
                            if _mask_role_pending(settings, src, 'nucleus_mask_stack'):
                                start = time.time()
                                from ._mask_workers import _sampled_ordinary_masks
                                with _sampled_ordinary_masks(mask_src, 'nucleus'):
                                    generate_cellpose_masks_sam(
                                        mask_src, settings, 'nucleus',
                                        progress_share=(files_processed, files_to_process))
                                stop = time.time()
                                duration = (stop - start)
                                time_ls.append(duration)
                                files_processed += 1
                                print_progress(files_processed, files_to_process, n_jobs=1, time_ls=time_ls, batch_size=None, operation_type=f'nucleus_mask_gen')

                        if gpu_plan is None and settings['pathogen_channel'] != None and 'pathogen' not in batch_first_roles:
                            cancellation_checkpoint()
                            time_ls=[]
                            if _mask_role_pending(settings, src, 'pathogen_mask_stack'):
                                start = time.time()
                                from ._mask_workers import _sampled_ordinary_masks
                                with _sampled_ordinary_masks(mask_src, 'pathogen'):
                                    generate_cellpose_masks_sam(
                                        mask_src, settings, 'pathogen',
                                        progress_share=(files_processed, files_to_process))
                                stop = time.time()
                                duration = (stop - start)
                                time_ls.append(duration)
                                files_processed += 1
                                print_progress(files_processed, files_to_process, n_jobs=1, time_ls=time_ls, batch_size=None, operation_type=f'pathogen_mask_gen')

                        for organelle_role in organelle_roles:
                            cancellation_checkpoint()
                            time_ls=[]
                            if _mask_role_pending(settings, src, f'{organelle_role}_mask_stack'):
                                start = time.time()
                                generate_organelle_masks_sam(
                                    mask_src, settings, organelle_role)
                                stop = time.time()
                                duration = (stop - start)
                                time_ls.append(duration)
                                files_processed += 1
                                print_progress(
                                    files_processed, files_to_process,
                                    n_jobs=1, time_ls=time_ls,
                                    batch_size=None,
                                    operation_type=f'{organelle_role}_mask_gen')

                        _report_mask_tiles(mask_src)
                        if settings.get('robustness_report'):
                            from .object import _run_robustness_report
                            for robust_role in ('cell', 'nucleus', 'pathogen'):
                                if settings.get(f'{robust_role}_channel') is not None:
                                    cancellation_checkpoint()
                                    _run_robustness_report(mask_src, settings, robust_role)

                        if settings.get('real_object_classifier') and not settings['timelapse']:
                            from .object_classifier import _drop_unreal_objects
                            cancellation_checkpoint()
                            _drop_unreal_objects(src, settings)

                        cancellation_checkpoint()
                        territory_folders = _cells_from_nuclei(mask_src, settings)

                        adjusted_cells = None
                        if settings['adjust_cells']:
                            if not settings['timelapse']:
                                if settings['pathogen_channel'] != None and settings['cell_channel'] != None and settings['nucleus_channel'] != None:
                                    start = time.time()
                                    cell_folder = os.path.join(mask_src, 'cell_mask_stack')
                                    nuclei_folder = os.path.join(mask_src, 'nucleus_mask_stack')
                                    parasite_folder = os.path.join(mask_src, 'pathogen_mask_stack')

                                    organelle_folder = None
                                    if settings.get('organelle_channel') is not None:
                                        candidate = os.path.join(mask_src, 'organelle_mask_stack')
                                        from .image_store import _mask_folder_exists
                                        if _mask_folder_exists(candidate):
                                            organelle_folder = candidate

                                    print(f'Adjusting cell masks with nuclei and pathogen masks')
                                    from .object import _run_seg_qc
                                    if gpu_plan is None:
                                        adjust_cell_masks(parasite_folder, cell_folder, nuclei_folder, organelle_folder, overlap_threshold=5, perimeter_threshold=30, n_jobs=settings['n_jobs'])
                                        _run_seg_qc(mask_src, settings, 'cell')
                                    else:
                                        from ._mask_workers import _finalize_adjusted_cells
                                        adjusted_cells = _finalize_adjusted_cells(mask_src, organelle_folder, n_jobs=settings['n_jobs'])
                                        _run_seg_qc(mask_src, settings, 'cell', mask_folder=adjusted_cells)
                                    stop = time.time()
                                    adjust_time = (stop-start)/60
                                    print(f'Cell mask adjustment: {adjust_time} min.')

                        if os.path.exists(os.path.join(src,'measurements')):
                            _pivot_counts_table(db_path=os.path.join(src,'measurements', 'measurements.db'))

                        field_format = export_format
                        merge_format = ('ome-zarr' if str(settings.get('mask_image_format')
                                                          or 'ome-zarr').strip().lower() == 'ome-zarr'
                                        else 'npy')
                        _load_and_concatenate_arrays(
                            src,
                            settings.get('channels'),
                            settings.get('cell_channel'),
                            settings.get('nucleus_channel'),
                            settings.get('pathogen_channel'),
                            settings.get('organelle_channel'),
                            organelle_chann_dims={
                                role: dim
                                for role in ORGANELLE_ROLES[1:]
                                if (dim := settings.get(
                                    f'{role}_channel')) is not None},
                            resume=settings.get('resume', False),
                            **({'mask_folders': {'cell': adjusted_cells}}
                               if adjusted_cells is not None else {}),
                            **({'mask_folders': territory_folders,
                                'cell_source': 'nucleus_territory'}
                               if territory_folders else {}),
                            image_format=merge_format,
                            **({'only_fields': chosen_fields}
                               if chosen_fields is not None else {}),
                        )
                        from ._mask_batches import _finish_role_settings
                        _finish_role_settings(mask_src)
                        from .image_store import _is_merged_store, _merged_store_path, verify_store
                        if merge_format == 'ome-zarr' and _is_merged_store(_merged_store_path(src)):
                            from .qt.i18n import tr
                            checked = verify_store(src)
                            if checked['mismatches']:
                                raise RuntimeError(tr(
                                    "fov.ome.zarr channel check failed: {problems}. The stored "
                                    "channels must equal the acquired pixels; nothing was deleted.",
                                    problems='; '.join(checked['mismatches'][:5])))
                            print(tr("fov.ome.zarr: {planes} channel planes of {fields} fields "
                                     "verified against their recorded checksums.",
                                     planes=checked['planes'], fields=checked['fields']))
                        _settle_run_originals(src, settings, merge_format,
                                              os.path.basename(os.path.normpath(source_folder)))
                        if settings.get('export_vvvv', False):
                            cancellation_checkpoint()
                            from .io import _export_vvvv_merged
                            _export_vvvv_merged(src)
                        if field_format == 'tiff':
                            cancellation_checkpoint()
                            from .image_store import export_merged
                            export_merged(src, field_format,
                                          workers=max(1, int(settings.get('n_jobs') or 1)))

                        if settings['timelapse'] and settings.get('motility_analysis', False):
                            cancellation_checkpoint()
                            from .timelapse import automated_motility_assay
                            automated_motility_assay(dict(
                                settings, src=src, reuse_existing_measurements=False))

                        if settings['timelapse'] and settings.get('timelapse_events'):
                            cancellation_checkpoint()
                            from .timelapse import _run_event_detection_step
                            _run_event_detection_step(src, settings)

                        if settings['plot']:
                            if not settings['timelapse']:
                                merged_src = _merged_source(src, merge_format)
                                if settings['test_mode'] == True:
                                    settings['examples_to_plot'] = len(
                                        _overlay_candidates(merged_src)
                                    ) if os.path.isdir(merged_src) else 0

                                plot_ledger = RunLedger('preprocess_generate_masks:overlay_plots')
                                try:
                                    files = _overlay_candidates(merged_src)
                                except Exception as e:
                                    print(f'Failed to plot image mask overly. Error: {e}')
                                    plot_ledger.record_failure(merged_src,
                                                               stage='list_merged', exc=e)
                                    files = []
                                else:
                                    random.shuffle(files)
                                time_ls = []

                                for i, file in enumerate(files):
                                    cancellation_checkpoint()
                                    start = time.time()
                                    if i+1 <= settings['examples_to_plot']:
                                        file_path = os.path.join(merged_src, file)

                                        with plot_ledger.item(
                                                file, stage='plot_mask_overlay',
                                                echo='Failed to plot image mask overly. Error'):
                                            plot_image_mask_overlay(
                                                file_path,
                                                settings['channels'],
                                                settings['cell_channel'],
                                                settings['nucleus_channel'],
                                                settings['pathogen_channel'],
                                                organelle_channel=settings.get('organelle_channel'),
                                                figuresize=10,
                                                percentiles=(1,99),
                                                thickness=3,
                                                save_pdf=True,
                                                outline_palette=settings.get(
                                                    'outline_palette',
                                                    'default'),
                                                organelle_channels={
                                                    role: settings.get(f'{role}_channel')
                                                    for role in ORGANELLE_ROLES[1:]
                                                    if settings.get(f'{role}_channel') is not None}
                                            )
                                            stop = time.time()
                                            duration = stop-start
                                            time_ls.append(duration)
                                            files_processed = i+1
                                            files_to_process = settings['examples_to_plot']
                                            print_progress(files_processed, files_to_process, n_jobs=1, time_ls=time_ls, batch_size=None, operation_type="Plot mask outlines")

                                plot_ledger.finalize()
                            else:
                                _plot_merged_arrays(_merged_source(src, merge_format), settings, plot_arrays)

                    _save_resolved_mask_settings(settings, source_folder)

                    from .accelerator import empty_cache as _release_device_cache
                    _release_device_cache(torch)
                    gc.collect()

                    try:
                        from .filters import _write_object_relationships
                        _write_object_relationships(
                            src, timelapse=bool(settings.get('timelapse')))
                    except Exception as exc:
                        print(f"WARNING: could not write the object "
                              f"relationships table for {src}: "
                              f"{type(exc).__name__}: {exc}")

                    from .utils import cleanup_pipeline_folders
                    from .io import _keep_originals
                    keep_intermediate = settings.get('keep_intermediate', False)
                    keep_original = _keep_originals(settings)
                    cleanup_pipeline_folders(src,
                                             keep_intermediate=keep_intermediate,
                                             keep_original=keep_original)

                    print("Successfully completed run")

        ledger.finalize()
        for source_folder in source_folders:
            db_path = os.path.join(format_path_for_system(source_folder),
                                   'measurements', 'measurements.db')
            from .measurement_store import legacy_database as _legacy_db
            if not os.path.isfile(db_path) and os.path.isfile(os.path.join(
                    os.path.dirname(db_path), 'spacr.duckdb')):
                ledger.stamp(os.path.join(os.path.dirname(db_path),
                                          'spacr.duckdb'))
            if _legacy_db(db_path) is not None:
                ledger.stamp(db_path)
                try:
                    from .filters import object_tables, write_relationships
                    if object_tables(db_path):
                        write_relationships(db_path)
                except Exception as exc:
                    print(f"WARNING: could not write the relationships "
                          f"table for {db_path}: "
                          f"{type(exc).__name__}: {exc}")

        from .artifacts import register_run_outputs
        register_run_outputs(
            module_key, settings, roots=source_folders, strict=False,
            run_id=run.run_id,
            status=(artifact_status.STATUS_COMPLETE if ledger.is_complete
                    else artifact_status.STATUS_PARTIAL))
    return


def preprocess_generate_masks_timelapse(settings):
    """Entry point for the standalone **Timelapse** module.

    Identical to :func:`preprocess_generate_masks` except that ``timelapse`` is
    forced on, so every well/field is grouped into a time stack, randomization
    is switched off, per-channel movies are written, and the objects listed in
    ``timelapse_objects`` are linked across frames and relabelled with their
    track IDs.

    Timelapse is a separate spaCR workflow rather than an option of mask
    generation, with its own module, its own settings group
    (:func:`spacr.settings.get_timelapse_settings`) and this entry point.

    :param settings: Settings dict; canonicalized via
        :func:`spacr.settings.get_timelapse_settings`. Same keys as
        :func:`preprocess_generate_masks` plus the ``timelapse_*`` tracking
        group. ``timelapse`` is overwritten with True.
    :returns: None. Same outputs as :func:`preprocess_generate_masks`, plus
        ``<src>/movies`` and track-relabelled masks.

    See Also:
        :func:`spacr.timelapse.automated_motility_assay` — the Motility Assay
        module, which consumes the tracked ``merged/*.npy`` this produces.
    """
    from .settings import get_timelapse_settings

    if settings is None:
        settings = {}
    from .psf_pipeline import (_validate_unmix_plate_scope,
                               _validate_unmix_matrix_scope)

    _validate_unmix_plate_scope(settings)
    _validate_unmix_matrix_scope(settings)
    if settings.get('timelapse', True) is False:
        print("Timelapse module: settings['timelapse'] was False — forcing it "
              "to True. Use the Mask module for non-timelapse segmentation.")
    settings = get_timelapse_settings(settings)
    return preprocess_generate_masks(settings)


_WATCH_DIR = 'spacr_watch'
_WATCH_LEDGER = 'watch_ledger.json'
_WATCH_PIPELINES = ('mask', 'mask_measure', 'mask_measure_classify')
_WATCH_SUFFIXES = ('.tif', '.tiff', '.png', '.jpg', '.jpeg', '.bmp', '.nd2',
                   '.czi', '.lif')
_WATCH_KEY_GROUPS = ('plateID', 'wellID', 'timeID', 'fieldID')
_WATCH_OUTPUT_DIRS = frozenset({_WATCH_DIR, 'orig', 'stack', 'masks', 'merged',
                               'measurements', 'results', 'test',
                               'fov.ome.zarr', 'crop.ome.zarr',
                               'crops.ome.zarr', 'datasets'})


from .settings_replay import (  # noqa: E402  item 1119: no torch for settings replay
    VOLUME_STORE_VERSION, WATCH_STORE_VERSION, _volume_replay_format,
    _watch_replay_format, _watch_truthy)


def _watch_number(settings, key, default, minimum=0.0):
    """Read a non-negative number from ``settings``.

    :param settings: the run settings.
    :param key: the settings key.
    :param default: used when the key is missing or blank.
    :param minimum: the smallest accepted value.
    :returns: the value as a float.
    :raises ValueError: naming the key, when the value is not a number or is
        below ``minimum``.
    """
    value = settings.get(key, default)
    if value is None or (isinstance(value, str) and not value.strip()):
        value = default
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f'{key} must be a number, not {value!r}.') from None
    if number < minimum:
        raise ValueError(f'{key} must be at least {minimum:g}, not {number:g}.')
    return number


def _watch_source_channels(settings):
    """Channel IDs needed before selected positions are stable without a map.

    Only confirmed numeric conventions with a documented channel origin are
    accepted. Sorting source channels makes position ``n`` correspond to
    origin + ``n`` once every preceding identity is present. A custom pattern
    or channel name cannot establish that origin.

    :param settings: watch settings with zero-based selected positions.
    :returns: decimal channel IDs from the source origin through the highest
        selected position.
    :raises ValueError: when selected positions are invalid or the convention
        cannot prove a numeric channel origin.
    """
    import ast

    from .regex_infer import _metadata_zero_based

    selected = settings.get('channels', [0, 1, 2, 3])
    if isinstance(selected, str):
        try:
            selected = ast.literal_eval(selected)
        except (ValueError, SyntaxError):
            selected = None
    if (not isinstance(selected, (list, tuple)) or not selected
            or any(type(value) is not int or value < 0 for value in selected)
            or len(set(selected)) != len(selected)):
        raise ValueError('watch_folder: channels must be distinct non-negative '
                         'zero-based positions.')
    convention = str(settings.get('metadata_type', 'cellvoyager'))
    known_numeric = {'cellvoyager', 'cq1', 'opera_phenix', 'imagexpress',
                     'arrayscan', 'arrayscan_kinetic', 'micromanager_mda',
                     'nikon_nis_xy'}
    if (settings.get('custom_regex') not in (None, '', 'None')
            or convention not in known_numeric):
        raise ValueError('watch_folder: this raw filename convention has no '
                         'documented numeric channel origin; provide a fixed '
                         'conversion_map.csv before starting the watch.')
    origin = 0 if 'chanID' in _metadata_zero_based(convention) else 1
    return {str(origin + position) for position in range(max(selected) + 1)}


def _watch_pattern(settings, extension, cache):
    """The compiled filename pattern the run groups files into fields with.

    ``custom_regex`` wins when it is set; otherwise the pattern of
    ``metadata_type`` for this extension. A convention without a pattern
    gives None, and every file then counts as one whole field.

    :param settings: the run settings.
    :param extension: the file extension without its dot.
    :param cache: a dict reused across calls so each pattern compiles once.
    :returns: a compiled pattern, or None.
    """
    import re

    if extension in cache:
        return cache[extension]
    from .regex_infer import _metadata_pattern

    custom = settings.get('custom_regex')
    try:
        if custom not in (None, '', 'None'):
            pattern = str(custom)
        else:
            pattern = _metadata_pattern(
                settings.get('metadata_type', 'cellvoyager'), extension)
        compiled = re.compile(pattern)
    except (KeyError, re.error, TypeError):
        compiled = None
    cache[extension] = compiled
    return compiled


def _watch_field_of(name, settings, cache):
    """Which field a file belongs to, and which channel it carries.

    :param name: the file name.
    :param settings: the run settings, for the filename pattern.
    :param cache: the pattern cache of :func:`_watch_pattern`.
    :returns: ``(field key, channel)``. The channel is None when the name
        carries none, and the file is then the whole field.
    """
    import re

    name = os.path.basename(name)
    stem, extension = os.path.splitext(name)
    pattern = _watch_pattern(settings, extension.lstrip('.').lower(), cache)
    match = pattern.match(name) if pattern is not None else None
    groups = match.groupdict() if match else {}
    channel = groups.get('chanID')
    parts = [str(groups[group]) for group in _WATCH_KEY_GROUPS
             if groups.get(group) not in (None, '')]
    if channel in (None, '') or not parts:
        parts, channel = [stem], None
    key = re.sub(r'[^A-Za-z0-9._-]+', '_', '_'.join(parts)).strip('._')
    return key or 'field', channel


def _watch_series_field_of(name, settings, cache):
    """Identify a mapped field series while retaining time in each image name.

    :param name: one acquired image basename or relative path.
    :param settings: the watch filename convention.
    :param cache: reusable compiled filename patterns.
    :returns: the series key, channel ID and time ID from the filename.
    :raises ValueError: when the configured convention cannot identify a series.
    """
    import re

    name = os.path.basename(name)
    extension = os.path.splitext(name)[1].lstrip('.').lower()
    pattern = _watch_pattern(settings, extension, cache)
    match = pattern.match(name) if pattern is not None else None
    groups = match.groupdict() if match else {}
    parts = [groups.get(key) for key in ('plateID', 'wellID', 'fieldID')]
    if any(part in (None, '') for part in parts) or not groups.get('timeID'):
        raise ValueError(f'watch filename settings do not identify the mapped series: {name}')
    key = re.sub(r'[^A-Za-z0-9._-]+', '_', '_'.join(map(str, parts))).strip('._')
    return key, groups.get('chanID'), groups.get('timeID')


def _watch_observed_field_of(name, settings, cache, series):
    """Group a seen image, leaving unrecognised mapped images incomplete.

    :param name: image name relative to the watched source folder.
    :param settings: watch filename convention.
    :param cache: reusable compiled filename patterns.
    :param series: whether the map declares whole timelapse fields, or
        ``'vendor'`` when each self-describing stack is one whole field.
    :returns: the observed field key and channel ID.
    """
    if series == 'vendor':
        return _watch_vendor_key(name), None
    if series:
        try:
            key, channel, _time = _watch_series_field_of(name, settings, cache)
            return key, channel
        except ValueError:
            pass
    return _watch_field_of(name, settings, cache)


def _watch_map_bytes(src):
    """Read at most 16 MiB of the local Convert map without following links.

    :param src: acquisition directory containing the default Convert map.
    :returns: immutable file bytes, or None when no map exists.
    :raises ValueError: for oversized, nonregular or changing metadata.
    """
    import stat

    from .convert import MAP_FILENAME

    path = os.path.join(src, MAP_FILENAME)
    if not os.path.lexists(path):
        return None
    if os.path.islink(path) or not os.path.isfile(path):
        raise ValueError(f'watch_folder: {path} must be a regular conversion map.')
    flags = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        raise ValueError(f'watch_folder: cannot safely open conversion_map.csv: {exc}') from exc
    with os.fdopen(descriptor, 'rb') as handle:
        before = os.fstat(handle.fileno())
        current = os.stat(path, follow_symlinks=False)
        if (not stat.S_ISREG(before.st_mode) or not stat.S_ISREG(current.st_mode)
                or (before.st_dev, before.st_ino) != (current.st_dev, current.st_ino)):
            raise ValueError('watch_folder: conversion_map.csv is not a stable regular file.')
        data = handle.read(16 * 1024 * 1024 + 1)
        after = os.fstat(handle.fileno())
    if len(data) > 16 * 1024 * 1024:
        raise ValueError('watch_folder: conversion_map.csv exceeds the 16 MiB limit.')
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError('watch_folder: conversion_map.csv changed while being read.')
    return data


def _watch_validate_map_channels(settings, channels):
    """Refuse schemas that raw preprocessing would compact or reinterpret.

    Convert assigns channel IDs 1..N; preprocessing writes present planes in
    ascending channel order. Requiring the same dense set in every field keeps
    selected zero-based positions attached to the same declared channel IDs.

    :param settings: watch settings containing selected positional channels.
    :param channels: mapped field keys to sets of assigned channel IDs.
    :returns: None when each field has one shared dense schema and valid indices.
    :raises ValueError: for sparse/mixed fields or invalid selected positions.
    """
    import ast

    combined = set().union(*channels.values())
    expected = set(range(1, len(combined) + 1))
    if combined != expected or any(values != expected for values in channels.values()):
        raise ValueError('mapped fields must share the same complete C01..CN channel '
                         'schema; sparse or mixed fields would shift channel positions. '
                         'Use complete acquisitions or separate watch folders.')
    selected = settings.get('channels', [0])
    if isinstance(selected, str):
        try:
            selected = ast.literal_eval(selected)
        except (ValueError, SyntaxError):
            selected = None
    if (not isinstance(selected, (list, tuple)) or not selected
            or any(type(value) is not int or value < 0 or value >= len(expected)
                   for value in selected)
            or len(set(selected)) != len(selected)):
        raise ValueError(f'channels must be distinct zero-based positions in the '
                         f'mapped channel schema (0..{len(expected) - 1}).')


def _watch_map_manifest(src, settings):
    """Validate a fixed Convert map and bind exact target names to each field.

    Projected and native Z fields need a dense channel-by-plane grid. Mapped
    timelapses additionally need every frame in a dense C-by-Z-by-T grid.

    :param src: acquisition directory containing converted images.
    :param settings: the watch filename convention and optional custom regex.
    :returns: field-to-target sets and the map SHA256, or two None values.
    :raises ValueError: when map identities are unsupported or ambiguous.
    """
    import csv
    import hashlib
    import io

    from .convert import _REQUIRED_MAP_COLUMNS, target_name

    data = _watch_map_bytes(src)
    if data is None:
        return None, None
    try:
        reader = csv.DictReader(io.StringIO(data.decode('utf-8-sig')))
        if not reader.fieldnames or not set(_REQUIRED_MAP_COLUMNS) <= set(reader.fieldnames):
            raise ValueError('required Convert map columns are missing')
        if len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError('duplicate column headers')
        groups, channels, planes, patterns, targets = {}, {}, {}, {}, set()
        series = _watch_truthy(settings.get('timelapse', False))
        for row in reader:
            name = row['target']
            if not name or name != os.path.basename(name) or '/' in name or '\\' in name:
                raise ValueError('targets must be plain output filenames')
            numbers = {key: int(row[key]) for key in ('field', 'channel', 'z', 't')}
            if any(value < 1 for value in numbers.values()):
                raise ValueError('output field/channel/z/t identifiers must be positive')
            expected = target_name(row['plate'], row['well'], **numbers)
            if name != expected or not row['source']:
                raise ValueError(f'target disagrees with its Convert metadata: {name}')
            if series:
                key, channel, time_id = _watch_series_field_of(name, settings, patterns)
                if not str(time_id).isdecimal() or int(time_id) != numbers['t']:
                    raise ValueError(f'watch filename settings do not identify the mapped time: {name}')
            else:
                if numbers['t'] != 1:
                    raise ValueError('mapped time series require timelapse=True')
                key, channel = _watch_field_of(name, settings, patterns)
            if channel is None or not str(channel).isdecimal() or int(channel) != numbers['channel']:
                raise ValueError(f'watch filename settings do not identify the mapped channel: {name}')
            plane = (numbers['channel'], numbers['z'], numbers['t'])
            if name in targets or plane in planes.setdefault(key, set()):
                raise ValueError(f'duplicate target or field channel/Z plane: {name}')
            targets.add(name)
            planes[key].add(plane)
            channels.setdefault(key, set()).add(numbers['channel'])
            groups.setdefault(key, set()).add(name)
        if not groups:
            raise ValueError('the conversion map has no output rows')
        _watch_validate_map_channels(settings, channels)
        for key, field_planes in planes.items():
            z_ids = {z for _channel, z, _time in field_planes}
            t_ids = {t for _channel, _z, t in field_planes}
            expected_planes = {(channel, z, t) for channel in channels[key]
                               for z in range(1, len(z_ids) + 1)
                               for t in range(1, len(t_ids) + 1)}
            if field_planes != expected_planes:
                raise ValueError(f'{key} must have a complete C01..CN by Z01..ZM '
                                 'by T0001..T grid; missing or sparse planes or '
                                 'frames would change the field series.')
    except (ValueError, TypeError, KeyError, UnicodeError, csv.Error) as exc:
        raise ValueError(f'watch_folder: invalid conversion_map.csv: {exc}') from exc
    return groups, hashlib.sha256(data).hexdigest()


def _watch_volume_plan(src, settings, manifest, map_sha256):
    """Plan exact T1 channel volumes from a previously validated Convert map.

    :param src: watched folder holding the fixed conversion map.
    :param settings: CellVoyager watch filename settings.
    :param manifest: validated field-to-target inventory.
    :param map_sha256: hash of that inventory's map bytes.
    :returns: field-to-volume output and ordered planar target names.
    :raises ValueError: for a changed map or a non-volumetric field grid.
    """
    import csv
    import hashlib
    import io

    data = _watch_map_bytes(src)
    if data is None or hashlib.sha256(data).hexdigest() != map_sha256:
        raise ValueError('watch_folder: conversion_map.csv changed during volume preflight.')
    plans, patterns = {}, {}
    for row in csv.DictReader(io.StringIO(data.decode('utf-8-sig'))):
        name = row['target']
        key, _channel = _watch_field_of(name, settings, patterns)
        if int(row['t']) != 1:
            raise ValueError('watch_folder: native Z requires exactly T1 in every mapped field.')
        channel, z = int(row['channel']), int(row['z'])
        plans.setdefault(key, {}).setdefault(channel, {})[z] = name
    if set(plans) != set(manifest):
        raise ValueError('watch_folder: native Z map fields changed during preflight.')
    result = {}
    for key, channels in plans.items():
        if any(len(planes) < 2 for planes in channels.values()):
            raise ValueError('watch_folder: native Z requires at least two mapped '
                             f'planes for every channel of {key}.')
        result[key] = [(planes[1], [planes[z] for z in sorted(planes)])
                       for _channel, planes in sorted(channels.items())]
    return result


def _watch_native_series_plan(src, settings, manifest, map_sha256):
    """Scope a complete fixed Convert time-volume map to independent fields.

    :param src: watched acquisition directory containing the immutable map.
    :param settings: explicit native TZYX Mask settings.
    :param manifest: validated whole-series field-to-target inventory.
    :param map_sha256: SHA256 of the complete acquisition map.
    :returns: per-field map bytes and exact source, stack and output names.
    :raises ValueError: for changed maps or incomplete native volume series.
    """
    import csv
    import hashlib
    import io

    from .io import _escaped_field_stem
    from .object_roles import ORGANELLE_ROLES

    data = _watch_map_bytes(src)
    if data is None or hashlib.sha256(data).hexdigest() != map_sha256:
        raise ValueError('watch_folder: conversion_map.csv changed during native series preflight.')
    reader = csv.DictReader(io.StringIO(data.decode('utf-8-sig')))
    rows = list(reader)
    plan = {}
    for key, names in manifest.items():
        selected = [row for row in rows if row['target'] in names]
        times = {int(row['t']) for row in selected}
        planes = {int(row['z']) for row in selected}
        channels = {int(row['channel']) for row in selected}
        roles = ('nucleus_channel', 'cell_channel', 'pathogen_channel',
                 *(f'{role}_channel' for role in ORGANELLE_ROLES))
        selected_channels = [settings.get(role) for role in roles
                             if settings.get(role) is not None]
        if (not selected_channels or any(type(index) is not int or index < 0
                or index >= len(channels) for index in selected_channels)):
            raise ValueError('watch_folder: native series object channels must '
                             'index the complete mapped channel list.')
        if len(times) < 2 or len(planes) < 2:
            raise ValueError('watch_folder: native series needs at least two mapped '
                             'timepoints and Z planes per field.')
        field = selected[0]
        identity = (field['plate'], field['well'], int(field['field']))
        output = io.StringIO(newline='')
        writer = csv.DictWriter(output, fieldnames=reader.fieldnames, lineterminator='\n')
        writer.writeheader()
        writer.writerows(selected)
        scoped = output.getvalue().encode('utf-8')
        stem = _escaped_field_stem(*identity, '')
        plan[key] = {
            'names': sorted(names), 'map_bytes': scoped,
            'map_sha256': hashlib.sha256(scoped).hexdigest(),
            'stacks': sorted(_escaped_field_stem(*identity, t) + '.npy' for t in times),
            'archive': stem + 'norm_timelapse.npz',
        }
    return plan


def _watch_stage_volumes(field_dir, plan):
    """Assemble checked planar snapshots into explicit ZYX TIFF inputs.

    :param field_dir: private field directory containing ``.watch_planar``.
    :param plan: channel output names and Z-ordered planar snapshot names.
    :returns: each derived TIFF basename mapped to its post-write SHA256.
        Partial writes remain private and are discarded on retry.
    :raises ValueError: for changed, ambiguous or incompatible image planes.
    """
    import tifffile

    from .cancellation import checkpoint
    from .tiff_io import write_tiff

    shapes, dtypes, digests = set(), set(), {}
    for output, names in plan:
        volume = None
        for index, name in enumerate(names):
            checkpoint()
            path = os.path.join(field_dir, '.watch_planar', name)
            with tifffile.TiffFile(path) as image:
                if len(image.series) != 1 or image.series[0].axes != 'YX':
                    raise ValueError(f'watch_folder: native Z needs one YX plane: {name}')
                plane = image.series[0].asarray()
            if plane.ndim != 2 or plane.dtype.kind not in 'uif' or not np.isfinite(plane).all():
                raise ValueError(f'watch_folder: native Z needs finite real YX intensities: {name}')
            shapes.add(plane.shape)
            dtypes.add(plane.dtype.str)
            if len(shapes) != 1 or len(dtypes) != 1:
                raise ValueError('watch_folder: native Z planes differ in shape or dtype.')
            if volume is None:
                volume = np.empty((len(names), *plane.shape), plane.dtype)
            volume[index] = plane
            del plane
        write_tiff(os.path.join(field_dir, output), volume, metadata={'axes': 'ZYX'})
        del volume
        checkpoint()
        digests[output] = _watch_artifact_sha256(os.path.join(field_dir, output))
    return digests


_WATCH_VENDOR_SUFFIXES = ('.ome.tiff', '.ome.tif', '.tiff', '.tif')


def _watch_vendor_key(name):
    """Name the field and plate token of one self-describing vendor stack.

    :param name: acquired stack basename or relative path.
    :returns: the stem without its TIFF or OME-TIFF suffix, keeping only
        letters and digits so derived CellVoyager names parse unambiguously.
    """
    import re

    stem = os.path.basename(name)
    for suffix in _WATCH_VENDOR_SUFFIXES:
        if stem.lower().endswith(suffix):
            stem = stem[:-len(suffix)]
            break
    return re.sub(r'[^A-Za-z0-9]+', '', stem) or 'field'


def _watch_vendor_layout(handle, mode):
    """Check that a TIFF declares the complete axes a vendor watch mode needs.

    The stack's own OME, ImageJ or shaped metadata is the acquisition's
    completion signal: it states every plane, and the file is complete only
    when each declared plane has its own page inside the file.

    :param handle: an open :class:`tifffile.TiffFile`.
    :param mode: ``'timelapse'`` (T, optional C and projected Z),
        ``'volume'`` (Z and optional C, T1) or ``'series'`` (T and Z,
        optional C).
    :returns: ``(series, axes, shape)`` of the single declared series.
    :raises ValueError: when the axes are undeclared, unsupported or too short
        for the mode, or a declared plane is not yet in the file.
    """
    if not (handle.is_ome or handle.is_imagej or handle.is_shaped):
        raise ValueError('the TIFF does not declare its dimensions (OME, ImageJ '
                         'or shaped metadata is required)')
    if len(handle.series) != 1:
        raise ValueError(f'the TIFF declares {len(handle.series)} series; one '
                         'field per file is required')
    series = handle.series[0]
    axes, shape = str(series.axes or ''), tuple(int(size) for size in series.shape)
    if (not axes.endswith('YX') or len(set(axes)) != len(axes)
            or set(axes) - set('TZCYX')):
        raise ValueError(f'declared axes {axes!r} must be T, Z and C before YX')
    sizes = dict(zip(axes, shape))
    times, planes = sizes.get('T', 1), sizes.get('Z', 1)
    needed = {'timelapse': times >= 2, 'volume': planes >= 2 and times == 1,
              'series': times >= 2 and planes >= 2}[mode]
    if not needed:
        raise ValueError(f'declared axes {axes!r} with shape {shape} do not fit '
                         f'the {mode} watch mode')
    declared = int(np.prod(shape[:-2], dtype=np.int64))
    pages = series.pages
    try:
        present = sum(pages[index] is not None for index in range(declared))
    except (IndexError, ValueError, OSError) as exc:
        raise ValueError(f'declared planes are not all in the file yet ({exc})') from None
    if len(pages) != declared or present != declared:
        raise ValueError(f'{present} of {declared} declared planes are in the file')
    return series, axes, shape


def _watch_vendor_unreadable(path, mode):
    """Why a self-describing vendor stack is not complete, or None.

    Every declared plane is decoded one page at a time, so a growing or
    truncated stack waits while memory stays at one plane.

    :param path: acquired stack.
    :param mode: vendor watch mode of :func:`_watch_vendor_layout`.
    :returns: None when every declared plane reads whole, else the reason.
    """
    import tifffile

    from .cancellation import PipelineCancelled, checkpoint

    if not path.lower().endswith(('.tif', '.tiff')):
        return ('without conversion_map.csv only self-describing TIFF or '
                'OME-TIFF stacks, ND2, CZI and LIF files and per-plane series '
                'with a companion can be watched; convert other formats first')
    try:
        with tifffile.TiffFile(path) as handle:
            series, _axes, shape = _watch_vendor_layout(handle, mode)
            for index in range(len(series.pages)):
                checkpoint()
                plane = series.pages[index].asarray()
                if plane.shape[-2:] != shape[-2:] or plane.size == 0:
                    return f'declared plane {index + 1} does not read whole'
    except PipelineCancelled:
        raise
    except Exception as exc:
        return f'{type(exc).__name__}: {exc}'
    return None


def _watch_vendor_channels(settings, declared):
    """Check that the selected channels index a vendor field's declared channels.

    :param settings: watch settings with zero-based selected channels.
    :param declared: number of channels the field declares.
    :raises ValueError: when a selected channel is outside the declared ones.
    """
    import ast

    selected = settings.get('channels', [0])
    if isinstance(selected, str):
        try:
            selected = ast.literal_eval(selected)
        except (ValueError, SyntaxError):
            selected = None
    if (not isinstance(selected, (list, tuple)) or not selected
            or any(type(value) is not int or value < 0 or value >= declared
                   for value in selected)):
        raise ValueError(f'channels must be zero-based positions within the '
                         f"stack's {declared} declared channel(s).")


def _watch_vendor_emit(field_dir, mode, settings, identity, sizes, planes):
    """Write a vendor field's planes under exact Convert names and plan its route.

    :param field_dir: private field directory.
    :param mode: vendor watch mode of :func:`_watch_vendor_layout`.
    :param settings: watch settings with zero-based selected channels.
    :param identity: ``(plate, well, field)`` of the derived Convert names.
    :param sizes: declared ``{'T', 'Z', 'C'}`` sizes of the field.
    :param planes: iterable of ``((t, z, c), source name, 2-D plane)`` in
        declared order, zero-based.
    :returns: ``(plane SHA256 by name, plan)``. The plan is the native Z
        ``[[volume, [planes by Z]], ...]`` list, the native series inventory,
        or None for a projected timelapse.
    :raises ValueError: when a selected or object channel is outside the
        declared channels.
    """
    import csv
    import hashlib
    import io as standard_io

    from .cancellation import checkpoint
    from .convert import MAP_FILENAME, target_name
    from .io import _escaped_field_stem
    from .tiff_io import write_tiff

    plate, well, field = identity
    _watch_vendor_channels(settings, sizes.get('C', 1))
    planar = field_dir if mode != 'volume' else os.path.join(field_dir, '.watch_planar')
    os.makedirs(planar, exist_ok=True)
    rows, digests = [], {}
    for (t, z, c), source, plane in planes:
        checkpoint()
        numbers = {'channel': c + 1, 'z': z + 1, 't': t + 1}
        name = target_name(plate, well, field, **numbers)
        path = os.path.join(planar, name)
        write_tiff(path, plane, metadata={'axes': 'YX'})
        digests[name] = _watch_artifact_sha256(path)
        rows.append({'target': name, 'source': source, 'plate': plate, 'well': well,
                     'field': field, **numbers})
    if mode == 'timelapse':
        return digests, None
    if mode == 'volume':
        volumes = {}
        for row in rows:
            volumes.setdefault(row['channel'], {})[row['z']] = row['target']
        return digests, [[planes_by_z[1], [planes_by_z[z] for z in sorted(planes_by_z)]]
                         for _channel, planes_by_z in sorted(volumes.items())]
    roles = ('nucleus_channel', 'cell_channel', 'pathogen_channel',
             *(f'{role}_channel' for role in ORGANELLE_ROLES))
    chosen = [settings.get(role) for role in roles if settings.get(role) is not None]
    if not chosen or any(type(index) is not int or index < 0
                         or index >= sizes.get('C', 1) for index in chosen):
        raise ValueError('native series object channels must index the '
                         "stack's declared channels.")
    output = standard_io.StringIO(newline='')
    writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    data = output.getvalue().encode('utf-8')
    with open(os.path.join(field_dir, MAP_FILENAME), 'xb') as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    times = sorted({row['t'] for row in rows})
    return digests, {
        'names': sorted(digests), 'map_sha256': hashlib.sha256(data).hexdigest(),
        'stacks': sorted(_escaped_field_stem(plate, well, field, t) + '.npy' for t in times),
        'archive': _escaped_field_stem(plate, well, field, '') + 'norm_timelapse.npz'}


def _watch_vendor_stage(field_dir, source, key, mode, settings):
    """Split a private vendor stack copy into exact Convert-named planes.

    :param field_dir: private field directory.
    :param source: the verified private copy under ``.watch_vendor``.
    :param key: field key, also used as the plate token.
    :param mode: vendor watch mode of :func:`_watch_vendor_layout`.
    :param settings: watch settings with zero-based selected channels.
    :returns: ``(plane SHA256 by name, plan)`` of :func:`_watch_vendor_emit`.
    :raises ValueError: when the copy no longer declares a complete stack or
        a selected channel is outside its declared channels.
    """
    import tifffile

    with tifffile.TiffFile(source) as handle:
        series, axes, shape = _watch_vendor_layout(handle, mode)
        sizes = dict(zip(axes, shape))

        def planes():
            """Yield each declared page as ``((t, z, c), source, plane)``."""
            for index, position in enumerate(np.ndindex(*shape[:-2])):
                place = dict(zip(axes, position))
                plane = series.pages[index].asarray()
                if plane.shape != shape[-2:]:
                    raise ValueError(f'declared plane {index + 1} does not read whole.')
                yield ((place.get('T', 0), place.get('Z', 0), place.get('C', 0)),
                       os.path.basename(source), plane)

        return _watch_vendor_emit(field_dir, mode, settings, (key, 'A01', 1),
                                  {'T': sizes.get('T', 1), 'Z': sizes.get('Z', 1),
                                   'C': sizes.get('C', 1)}, planes())


_WATCH_CONTAINER_SUFFIXES = ('.nd2', '.czi', '.lif')

_WATCH_VENDOR_READERS = {
    '.nd2': ('nd2', 'nd2', 'pip install "spacr[vendor-watch]"'),
    '.czi': ('czifile', 'czifile>=2026.3.12 (Python 3.12 or newer)',
             'pip install -U "czifile>=2026.3.12"'),
    '.lif': ('liffile', 'liffile (Python 3.12 or newer)', 'pip install "spacr[vendor-watch]"'),
}


def _watch_companion_kind(name):
    """Which acquisition companion a file is, or None.

    :param name: file basename or relative path.
    :returns: ``'micromanager'`` for ``metadata.txt``, ``'ome_companion'``
        for ``*.companion.ome``, ``'harmony'`` for an Opera/Operetta
        ``Index.xml`` or ``Index.idx.xml``, else None.
    """
    base = os.path.basename(name).lower()
    if base == 'metadata.txt':
        return 'micromanager'
    if base.endswith('.companion.ome'):
        return 'ome_companion'
    if base in ('index.xml', 'index.idx.xml'):
        return 'harmony'
    return None


def _watch_vendor_reader(extension):
    """Import the optional reader of one container format.

    :param extension: ``'.nd2'``, ``'.czi'`` or ``'.lif'``.
    :returns: the imported reader module.
    :raises ValueError: naming the install command (the optional
        ``vendor-watch`` extra for ND2 and LIF) when the reader is missing or
        too old.
    """
    import importlib

    from .qt.i18n import tr

    module_name, requirement, command = _WATCH_VENDOR_READERS[extension]
    try:
        module = importlib.import_module(module_name)
    except ImportError:
        module = None
    if module is not None and extension == '.czi' and not hasattr(module, 'CziImage'):
        module = None
    if module is None:
        raise ValueError(tr('Watching {extension} files needs the optional reader '
                            '{requirement}. Install it with: {command}',
                            extension=extension, requirement=requirement,
                            command=command))
    return module


def _watch_vendor_token(text):
    """Keep only the letters and digits of a vendor plate token."""
    import re

    return re.sub(r'[^A-Za-z0-9]+', '', str(text)) or 'acquisition'


def _watch_well_label(row, column):
    """Name a one-based plate row and column as a well, e.g. ``(3, 7) -> 'C07'``."""
    letters, row = '', int(row)
    while row > 0:
        row, rest = divmod(row - 1, 26)
        letters = chr(65 + rest) + letters
    return f'{letters or "A"}{int(column):02d}'


def _watch_vendor_field(kind, unit, plate, well, field, sizes, planes, members,
                        reason=None, voxel=None):
    """Describe one watched field of a container or companion-described series.

    :param kind: ``'nd2'``, ``'czi'``, ``'lif'``, ``'micromanager'``,
        ``'ome_companion'`` or ``'harmony'``.
    :param unit: basename of the container or companion file.
    :param plate: plate token, letters and digits only.
    :param well: well name of the derived Convert names.
    :param field: one-based field number.
    :param sizes: declared ``{'T', 'Z', 'C'}`` sizes.
    :param planes: ``{(t, z, c): (member basename, locator)}``, zero-based.
    :param members: basenames of every file the field reads, with the unit.
    :param reason: why the field cannot be complete yet, or None.
    :param voxel: ``{'z': um or None, 'xy': um or None}`` the file declares,
        or None when it declares neither.
    :returns: the field description.
    """
    declared = sizes['T'] * sizes['Z'] * sizes['C']
    inside = all(0 <= t < sizes['T'] and 0 <= z < sizes['Z'] and 0 <= c < sizes['C']
                 for t, z, c in planes)
    if reason is None and not inside:
        reason = 'the metadata lists planes outside its declared dimensions'
    if reason is None and len(planes) != declared:
        reason = f'{len(planes)} of {declared} declared planes are listed'
    return {'kind': kind, 'unit': unit, 'key': f'{plate}_{well}_{int(field)}',
            'plate': plate, 'well': well, 'field': int(field), 'sizes': dict(sizes),
            'planes': planes, 'members': sorted({unit, *members}), 'reason': reason,
            'voxel_um': dict(voxel or {})}


def _watch_czi_declared(text):
    """Read the T, Z, C and scene sizes a CZI's own metadata declares."""
    import re

    declared = {}
    for axis, size in re.findall(r'<Size([TZCS])>\s*(\d+)\s*</Size\1>', text or ''):
        declared.setdefault(axis, int(size))
    return declared


def _watch_nd2_voxel(handle, sizes):
    """The calibrated pixel size and Z step an ND2 declares.

    :param handle: an open ``nd2.ND2File``.
    :param sizes: its axis sizes; Z counts only when the file has Z planes.
    :returns: ``{'z': um or None, 'xy': um or None}``.
    """
    try:
        calibrated = tuple(handle.metadata.channels[0].volume.axesCalibrated)
        x, y, z = handle.voxel_size()
    except Exception:
        return {'z': None, 'xy': None}
    return {'xy': _watch_square_um(x, y) if all(calibrated[:2]) else None,
            'z': _watch_um(z) if sizes.get('Z', 1) > 1 and calibrated[2] else None}


def _watch_czi_voxel(text, planes):
    """The pixel size and Z step a CZI's ``Scaling`` metadata declares.

    CZI distances are in metres; a zero distance means not declared.

    :param text: the CZI metadata XML.
    :param planes: Z planes in the scene; Z counts only above 1.
    :returns: ``{'z': um or None, 'xy': um or None}``.
    """
    import re

    scaling = re.search(r'<Scaling>(.*?)</Scaling>', text or '', re.S)
    found = {}
    for axis, value in re.findall(r'<Distance Id="([XYZ])"\s*>.*?<Value>([^<]*)</Value>',
                                  scaling.group(1) if scaling else '', re.S):
        found.setdefault(axis, _watch_um(value, 1e6))
    return {'xy': _watch_square_um(found.get('X'), found.get('Y')),
            'z': found.get('Z') if planes > 1 else None}


def _watch_lif_voxel(image, sizes):
    """The pixel size and Z step one LIF image declares through its coordinates.

    :param image: a ``liffile`` image; its spatial coordinates are in metres.
    :param sizes: its axis sizes; Z counts only above 1 plane.
    :returns: ``{'z': um or None, 'xy': um or None}``.
    """
    def step(axis):
        """The spacing of one axis in micrometres, or None."""
        try:
            values = np.asarray(image.coords[axis], dtype=float)
        except Exception:
            return None
        return _watch_um(abs(values[1] - values[0]), 1e6) if values.size >= 2 else None

    return {'xy': _watch_square_um(step('X'), step('Y')),
            'z': step('Z') if sizes.get('Z', 1) > 1 else None}


def _watch_tiff_voxel(path):
    """The physical pixel size and Z step an OME-TIFF stack declares.

    :param path: the stack.
    :returns: ``{'z': um or None, 'xy': um or None}``; both None for a TIFF
        without OME physical sizes.
    """
    import re

    import tifffile

    try:
        with tifffile.TiffFile(path) as handle:
            text = handle.ome_metadata if handle.is_ome else None
    except Exception:
        text = None
    pixels = re.search(r'<(?:\w+:)?Pixels\b([^>]*)>', text or '')
    attributes = dict(re.findall(r'(\w+)="([^"]*)"', pixels.group(1) if pixels else ''))

    def size(axis):
        """One OME physical size in micrometres, or None."""
        scale = _WATCH_OME_UNITS.get(attributes.get(f'PhysicalSize{axis}Unit', '\u00b5m'))
        return _watch_um(attributes.get(f'PhysicalSize{axis}'), scale) if scale else None

    planes = attributes.get('SizeZ', '1')
    return {'xy': _watch_square_um(size('X'), size('Y')),
            'z': size('Z') if planes.isdigit() and int(planes) > 1 else None}


_WATCH_VOXEL_KEYS = (('z', 'voxel_size_z_um'), ('xy', 'voxel_size_xy_um'))


def _watch_field_voxel(settings, declared, label):
    """Fill a 3-D field's unset voxel sizes from what its file declares.

    A value in the settings always wins; only ``voxel_size_z_um`` or
    ``voxel_size_xy_um`` left unset is taken from the file. A Measure recipe
    without its own voxel size takes the field's resolved one.

    :param settings: the watch run settings.
    :param declared: ``{'z': um or None, 'xy': um or None}`` from the file.
    :param label: names the file's metadata in the run log, e.g.
        ``'ND2 metadata'``.
    :returns: ``(field settings, record)``; the record holds ``z_um``,
        ``xy_um`` and each value's ``source``.
    """
    declared = declared or {}
    resolved, source = dict(settings), {}
    for axis, key in _WATCH_VOXEL_KEYS:
        if settings.get(key) is not None:
            source[axis] = 'settings'
        elif declared.get(axis) is not None:
            resolved[key] = float(declared[axis])
            source[axis] = label
        else:
            source[axis] = 'not declared'
    measure = settings.get('watch_measure_snapshot')
    if isinstance(measure, dict):
        measure = dict(measure)
        if measure.get('anisotropy') is None:
            for _axis, key in _WATCH_VOXEL_KEYS:
                if measure.get(key) is None and resolved.get(key) is not None:
                    measure[key] = resolved[key]
        resolved['watch_measure_snapshot'] = measure
    return resolved, {'z_um': resolved.get('voxel_size_z_um'),
                      'xy_um': resolved.get('voxel_size_xy_um'), 'source': source}


def _watch_voxel_known(settings):
    """Whether settings give a 3-D run its z/xy relationship."""
    return settings.get('anisotropy') is not None or all(
        settings.get(key) is not None for _axis, key in _WATCH_VOXEL_KEYS)


def _watch_check_field_voxel(settings):
    """Refuse a 3-D field whose voxel size is still unknown after its file was read.

    :param settings: the field settings of :func:`_watch_field_voxel`.
    :raises ValueError: naming the settings to fill in.
    """
    from copy import deepcopy

    if not _watch_voxel_known(settings):
        raise ValueError('the file declares no voxel size; set voxel_size_z_um and '
                         'voxel_size_xy_um (or anisotropy) for this watch.')
    measure = settings.get('watch_measure_snapshot')
    if isinstance(measure, dict):
        from .measure import resolve_measurement_spacing
        from .settings import get_measure_crop_settings

        resolve_measurement_spacing(get_measure_crop_settings(deepcopy(measure)), 3)


def _watch_vendor_recipe(settings):
    """Default the volumetric recipe of a Z or T-by-Z watch of vendor stacks.

    Without ``conversion_map.csv`` a ``z_stack`` or ``t_stack`` watch reads
    each acquired stack as one 3-D field, and those modes run only the
    volumetric recipe. Unset recipe keys are filled in: ``z_segmentation_mode``
    becomes ``'volumetric'`` (the Make Masks default ``'project'`` cannot run
    such a watch and counts as unset), a Z watch gets ``z_axis=0`` and a
    T-by-Z watch ``t_axis_order='TZYX'``. A value the user chose otherwise is
    kept, so the watch's own check still explains it.

    :param settings: the watch run settings.
    :returns: ``(settings, {key: value filled in})``; the input is not changed.
    """
    from .convert import MAP_FILENAME
    from .utils import normalize_src_path

    if not _watch_truthy(settings.get('z_stack', False)):
        return settings, {}
    try:
        src = normalize_src_path(settings.get('src'))
        if isinstance(src, list):
            src = src[0] if len(src) == 1 else None
        src = os.path.abspath(os.path.expanduser(str(src))) if src else None
        if (src is None or not os.path.isdir(src)
                or os.path.lexists(os.path.join(src, MAP_FILENAME))):
            return settings, {}
    except (ValueError, TypeError, OSError):
        return settings, {}
    filled = {}
    if settings.get('z_segmentation_mode') in (None, '', 'project'):
        filled['z_segmentation_mode'] = 'volumetric'
    if _watch_truthy(settings.get('t_stack', False)):
        if (settings.get('t_axis_order') in (None, '')
                and settings.get('t_axis') is None and settings.get('z_axis') is None):
            filled['t_axis_order'] = 'TZYX'
    elif settings.get('z_axis') is None and not _watch_truthy(settings.get('timelapse', False)):
        filled['z_axis'] = 0
    return ({**settings, **filled} if filled else settings), filled


def _watch_container_fields(path, name):
    """Describe every position of an ND2, CZI or LIF file as a watched field.

    The file's own dimension metadata is its completion signal: an ND2 must
    hold every frame its experiment loops declare, a CZI every scene, time,
    Z and channel its metadata declares, and every LIF image must open.
    Positions (ND2 P, CZI scenes, LIF images and their mosaic tiles) each
    become one field of well A01, numbered from 1.

    :param path: the container to read.
    :param name: its name relative to the watched folder.
    :returns: field descriptions of :func:`_watch_vendor_field`.
    :raises ValueError: when the reader is missing or the file does not yet
        hold everything its metadata declares.
    """
    extension = os.path.splitext(path)[1].lower()
    module = _watch_vendor_reader(extension)
    unit = os.path.basename(name)
    plate = _watch_vendor_token(os.path.splitext(unit)[0])
    kind = extension.lstrip('.')
    fields = []
    if extension == '.nd2':
        with module.ND2File(path) as handle:
            sizes = {axis: int(size) for axis, size in handle.sizes.items()}
            other = sorted(set(sizes) - set('PTZCYX'))
            if other:
                raise ValueError(f'ND2 axes {other} are not supported; only P, T, Z, '
                                 'C, Y and X are')
            expected = int(np.prod([int(loop.count) for loop in handle.experiment or []],
                                   dtype=np.int64))
            indices = handle.loop_indices
            written = int(handle.attributes.sequenceCount)
            if written < max(expected, 1) or written != len(indices):
                raise ValueError(f'{written} of {max(expected, 1)} declared frames '
                                 'are in the file')
            channels = sizes.get('C', 1)
            positions = {}
            for frame, place in enumerate(indices):
                planes = positions.setdefault(int(place.get('P', 0)), {})
                for channel in range(channels):
                    planes[(int(place.get('T', 0)), int(place.get('Z', 0)), channel)] = (
                        unit, ('nd2', frame, channel))
            shape = {'T': sizes.get('T', 1), 'Z': sizes.get('Z', 1), 'C': channels}
            voxel = _watch_nd2_voxel(handle, sizes)
            for position, planes in sorted(positions.items()):
                fields.append(_watch_vendor_field(kind, unit, plate, 'A01', position + 1,
                                                  shape, planes, [unit], voxel=voxel))
    elif extension == '.czi':
        with module.CziFile(path) as handle:
            text = handle.metadata()
            declared = _watch_czi_declared(text)
            scenes = list(handle.scenes.items())
            if declared.get('S', 1) > max(len(scenes), 1):
                raise ValueError(f'{len(scenes)} of {declared["S"]} declared scenes '
                                 'are in the file')
            for position, (scene, image) in enumerate(scenes):
                sizes = {axis: int(size) for axis, size in image.sizes.items()}
                other = sorted(set(sizes) - set('TZCYX'))
                if other:
                    raise ValueError(f'CZI axes {other} are not supported; only T, Z, '
                                     'C, Y and X are')
                for axis in 'TZC':
                    if declared.get(axis, 1) > sizes.get(axis, 1):
                        raise ValueError(f'scene {scene} holds {sizes.get(axis, 1)} of '
                                         f'{declared[axis]} declared {axis} positions')
                shape = {axis: sizes.get(axis, 1) for axis in 'TZC'}
                planes = {(t, z, c): (unit, ('czi', scene, t, z, c))
                          for t, z, c in np.ndindex(shape['T'], shape['Z'], shape['C'])}
                fields.append(_watch_vendor_field(kind, unit, plate, 'A01', position + 1,
                                                  shape, planes, [unit],
                                                  voxel=_watch_czi_voxel(text, shape['Z'])))
    else:
        with module.LifFile(path) as handle:
            position = 0
            for index, image in enumerate(handle.images):
                sizes = {axis: int(size) for axis, size in image.sizes.items()}
                other = sorted(set(sizes) - set('TMZCYX'))
                shape = {axis: sizes.get(axis, 1) for axis in 'TZC'}
                for tile in range(sizes.get('M', 1) if not other else 1):
                    position += 1
                    if other:
                        fields.append(_watch_vendor_field(
                            kind, unit, plate, 'A01', position, shape, {}, [unit],
                            f'LIF image {image.name!r} has unsupported axes {other}'))
                        continue
                    planes = {(t, z, c): (unit, ('lif', index, t, tile, z, c))
                              for t, z, c in np.ndindex(shape['T'], shape['Z'],
                                                        shape['C'])}
                    fields.append(_watch_vendor_field(kind, unit, plate, 'A01', position,
                                                      shape, planes, [unit],
                                                      voxel=_watch_lif_voxel(image, sizes)))
    if not fields:
        raise ValueError('the file declares no images')
    return fields


def _watch_micromanager_fields(path, name):
    """Describe a Micro-Manager per-plane acquisition from its ``metadata.txt``.

    The summary declares the frame, slice and channel counts (or
    ``IntendedDimensions``); each ``FrameKey-t-c-z`` or ``Coords-<file>``
    entry places one per-plane TIFF. Each position becomes one field of well
    A01, numbered from 1; the plate token is the acquisition folder (the
    parent of a ``Pos<n>`` or ``Default`` folder).

    :param path: the ``metadata.txt`` to read.
    :param name: its name relative to the watched folder.
    :returns: field descriptions of :func:`_watch_vendor_field`.
    :raises ValueError: when the file is not complete JSON yet.
    """
    import json
    import re

    with open(path, encoding='utf-8') as handle:
        data = json.load(handle)
    summary = data.get('Summary') if isinstance(data, dict) else None
    if not isinstance(summary, dict):
        raise ValueError('metadata.txt has no Summary')
    intended = summary.get('IntendedDimensions') or {}
    sizes = {'T': int(intended.get('time', summary.get('Frames', 1)) or 1),
             'Z': int(intended.get('z', summary.get('Slices', 1)) or 1),
             'C': int(intended.get('channel', summary.get('Channels', 1)) or 1)}
    names = list(summary.get('ChNames') or [])
    folder = os.path.dirname(name)
    acquisition = os.path.basename(folder)
    if re.fullmatch(r'(?i)pos\d+|default', acquisition or '') and os.path.dirname(folder):
        acquisition = os.path.basename(os.path.dirname(folder))
    plate = _watch_vendor_token(acquisition or 'micromanager')
    unit = os.path.basename(name)
    default = int(summary.get('PositionIndex', 0) or 0)
    positions = {}
    for key, value in data.items():
        if not isinstance(value, dict):
            continue
        if key.startswith('Coords-'):
            filename = key[len('Coords-'):]
            place = (int(value.get('time', 0) or 0), int(value.get('z', 0) or 0),
                     int(value.get('channel', 0) or 0))
            position = int(value.get('position', default) or 0)
        elif key.startswith('FrameKey-'):
            parts = key.split('-')[1:4]
            if len(parts) != 3 or not all(part.isdecimal() for part in parts):
                continue
            t, c, z = (int(part) for part in parts)
            place = (t, z, c)
            filename = value.get('FileName') or (
                f'img_{t:09d}_{names[c]}_{z:03d}.tif' if c < len(names) else None)
            position = int(value.get('PositionIndex', default) or 0)
        else:
            continue
        if filename:
            positions.setdefault(position, {})[place] = (
                os.path.basename(str(filename)), ('page', 0))
    if not positions:
        positions[default] = {}
    return [_watch_vendor_field('micromanager', unit, plate, 'A01', position + 1, sizes,
                                planes, [member for member, _locator in planes.values()])
            for position, planes in sorted(positions.items())]


def _watch_xml_children(element, tag):
    """Child elements of one local tag name, ignoring XML namespaces."""
    return [child for child in element if child.tag.rsplit('}', 1)[-1] == tag]


def _watch_ome_companion_fields(path, name):
    """Describe a multi-file OME-TIFF set from its ``*.companion.ome``.

    Each OME ``Image`` is one field, sized by its ``Pixels`` and placed by its
    ``TiffData`` entries (file, first IFD, first Z/T/C and plane count in the
    declared dimension order). Plate wells and well samples name the well and
    field when the companion has a ``Plate``; otherwise images are fields of
    well A01 in order.

    :param path: the companion to read.
    :param name: its name relative to the watched folder.
    :returns: field descriptions of :func:`_watch_vendor_field`.
    :raises ValueError: when the companion is not complete XML yet.
    """
    import xml.etree.ElementTree as ET

    root = ET.parse(path).getroot()
    unit = os.path.basename(name)
    plate = _watch_vendor_token(unit[:-len('.companion.ome')])
    wells = {}
    for plate_element in _watch_xml_children(root, 'Plate'):
        for well in _watch_xml_children(plate_element, 'Well'):
            label = _watch_well_label(int(well.get('Row', 0)) + 1,
                                      int(well.get('Column', 0)) + 1)
            for number, sample in enumerate(_watch_xml_children(well, 'WellSample'), 1):
                for reference in _watch_xml_children(sample, 'ImageRef'):
                    wells[reference.get('ID')] = (label, number)
    fields = []
    for index, image in enumerate(_watch_xml_children(root, 'Image')):
        pixels = _watch_xml_children(image, 'Pixels')
        if not pixels:
            raise ValueError(f'OME image {index} has no Pixels')
        pixels = pixels[0]
        sizes = {axis: int(pixels.get(f'Size{axis}', 1) or 1) for axis in 'TZC'}
        order = str(pixels.get('DimensionOrder', 'XYZCT'))[2:]
        if sorted(order) != ['C', 'T', 'Z']:
            raise ValueError(f'OME image {index} has dimension order {order!r}')
        slow = tuple(reversed(order))
        shape = tuple(sizes[axis] for axis in slow)
        total = int(np.prod(shape))
        planes, reason = {}, None
        for data in _watch_xml_children(pixels, 'TiffData'):
            uuid = _watch_xml_children(data, 'UUID')
            filename = uuid[0].get('FileName') if uuid else None
            if not filename:
                reason = 'a TiffData entry names no file'
                break
            first = {axis: int(data.get(f'First{axis}', 0) or 0) for axis in 'TZC'}
            ifd = int(data.get('IFD', 0) or 0)
            start = int(np.ravel_multi_index(tuple(first[axis] for axis in slow), shape))
            count = int(data.get('PlaneCount') or (1 if data.get('IFD') is not None
                                                   else total - start))
            if start + count > total:
                reason = 'a TiffData entry runs past the declared planes'
                break
            for offset in range(count):
                place = dict(zip(slow, np.unravel_index(start + offset, shape)))
                planes[(int(place['T']), int(place['Z']), int(place['C']))] = (
                    os.path.basename(filename), ('page', ifd + offset))
        well, field = wells.get(image.get('ID'), ('A01', index + 1))
        fields.append(_watch_vendor_field(
            'ome_companion', unit, plate, well, field, sizes, planes,
            [member for member, _locator in planes.values()], reason))
    if not fields:
        raise ValueError('the companion declares no images')
    return fields


def _watch_harmony_fields(path, name):
    """Describe an Opera/Operetta Harmony export from its index file.

    ``Index.xml`` (or ``Index.idx.xml``) lists every exported image with its
    row, column, field, plane, timepoint and channel; that list is the
    completion signal. Each (row, column, field) is one field, named by its
    real well and field number, with the plate token from ``PlateID``.

    :param path: the index to read.
    :param name: its name relative to the watched folder.
    :returns: field descriptions of :func:`_watch_vendor_field`.
    :raises ValueError: when the index is not complete XML yet.
    """
    import xml.etree.ElementTree as ET

    root = ET.parse(path).getroot()
    unit = os.path.basename(name)

    def text(element, tag):
        """The stripped text of the first child ``tag``, or ''."""
        found = _watch_xml_children(element, tag)
        return (found[0].text or '').strip() if found else ''

    plate = None
    for plates in _watch_xml_children(root, 'Plates'):
        for element in _watch_xml_children(plates, 'Plate'):
            plate = plate or text(element, 'PlateID') or text(element, 'Name')
    plate = _watch_vendor_token(plate or os.path.basename(os.path.dirname(name)) or 'harmony')
    records = {}
    for images in _watch_xml_children(root, 'Images'):
        for image in _watch_xml_children(images, 'Image'):
            url = text(image, 'URL')
            numbers = [text(image, tag) for tag in ('Row', 'Col', 'FieldID', 'TimepointID',
                                                     'PlaneID', 'ChannelID')]
            if not url or not all(value.lstrip('-').isdecimal() for value in numbers):
                raise ValueError('an index image entry lacks its URL or position')
            row, column, field, time_id, plane_id, channel_id = (int(v) for v in numbers)
            records.setdefault((row, column, field), []).append(
                (time_id, plane_id, channel_id, os.path.basename(url.replace('\\', '/'))))
    fields = []
    for (row, column, field), items in sorted(records.items()):
        times = sorted({item[0] for item in items})
        depths = sorted({item[1] for item in items})
        channels = sorted({item[2] for item in items})
        sizes = {'T': len(times), 'Z': len(depths), 'C': len(channels)}
        planes = {(times.index(t), depths.index(z), channels.index(c)): (member, ('page', 0))
                  for t, z, c, member in items}
        reason = None if len(planes) == len(items) else 'the index lists one plane twice'
        fields.append(_watch_vendor_field(
            'harmony', unit, plate, _watch_well_label(row, column), field, sizes, planes,
            [item[3] for item in items], reason))
    if not fields:
        raise ValueError('the index lists no images')
    return fields


def _watch_vendor_describe(path, name):
    """Describe the watched fields of one container or companion file.

    :param path: the file to read.
    :param name: its name relative to the watched folder.
    :returns: field descriptions of :func:`_watch_vendor_field`.
    """
    kind = _watch_companion_kind(name)
    if kind == 'micromanager':
        return _watch_micromanager_fields(path, name)
    if kind == 'ome_companion':
        return _watch_ome_companion_fields(path, name)
    if kind == 'harmony':
        return _watch_harmony_fields(path, name)
    return _watch_container_fields(path, name)


def _watch_vendor_plane(handles, folder, member, locator):
    """Read one declared plane of a described vendor field.

    :param handles: open readers by member name, reused and closed by the caller.
    :param folder: directory holding the field's members.
    :param member: basename of the file holding the plane.
    :param locator: ``('page', index)``, ``('nd2', frame, channel)``,
        ``('czi', scene, t, z, c)`` or ``('lif', image, t, tile, z, c)``.
    :returns: the plane as a 2-D array.
    """
    kind = locator[0]
    handle = handles.get(member)
    if handle is None:
        path = os.path.join(folder, member)
        if kind == 'page':
            import tifffile

            handle = tifffile.TiffFile(path)
        elif kind == 'nd2':
            handle = _watch_vendor_reader('.nd2').ND2File(path)
        elif kind == 'czi':
            handle = _watch_vendor_reader('.czi').CziFile(path)
        else:
            handle = _watch_vendor_reader('.lif').LifFile(path)
        handles[member] = handle
    if kind == 'page':
        page = handle.pages[locator[1]]
        offsets = tuple(getattr(page, 'dataoffsets', ()) or ())
        counts = tuple(getattr(page, 'databytecounts', ()) or ())
        size = handle.filehandle.size
        if (len(offsets) != len(counts) or any(
                offset + count > size
                for offset, count in zip(offsets, counts))):
            raise ValueError(f'{member} page {locator[1]} is truncated: its '
                             'data runs past the end of the file')
        return np.asarray(page.asarray())
    if kind == 'nd2':
        plane = np.asarray(handle.read_frame(locator[1]))
        return plane[locator[2]] if plane.ndim == 3 else plane
    if kind == 'czi':
        _kind, scene, t, z, c = locator
        image = handle.scenes[scene]
        selection = {axis: value for axis, value in zip('TZC', (t, z, c))
                     if axis in image.sizes}
        return np.asarray(image(**selection).asarray())
    _kind, index, t, tile, z, c = locator
    image = handle.images[index]
    selection = {axis: value for axis, value in zip('TMZC', (t, tile, z, c))
                 if axis in image.sizes}
    if hasattr(image, 'frame'):
        return np.asarray(image.frame(**selection))
    return _lif_plane_from_whole_image(handle, index, image, selection)


_LIF_WHOLE_IMAGES = weakref.WeakKeyDictionary()


def _lif_plane_from_whole_image(handle, index, image, selection):
    """One plane of a LIF image through a ``liffile`` that has no ``frame``.

    The ``liffile`` releases Python 3.10 and 3.11 can install read a whole
    image with ``asarray`` only. The image is read once, kept while its
    reader is open for the planes that follow, and indexed by its ``dims``.

    :param handle: the open ``liffile.LifFile``.
    :param index: image index within the file.
    :param image: the ``liffile`` image.
    :param selection: plane index by axis letter among ``T``, ``M``, ``Z``,
        ``C``.
    :returns: the plane as a 2-D (or 2-D plus samples) array.
    """
    cache = _LIF_WHOLE_IMAGES.setdefault(handle, {})
    data = cache.get(index)
    if data is None:
        data = np.asarray(image.asarray())
        cache[index] = data
    spatial = {'Y', 'X', 'S'}
    return data[tuple(slice(None) if axis in spatial else int(selection.get(axis, 0))
                      for axis in image.dims)]


def _watch_vendor_planes(folder, description):
    """Yield every declared plane of a described field in T, Z, C order.

    :param folder: directory holding the field's members.
    :param description: field description of :func:`_watch_vendor_field`.
    :returns: generator of ``((t, z, c), member, plane)``.
    :raises ValueError: when a plane is not 2-D or differs in size.
    """
    handles, shape = {}, None
    try:
        for place in sorted(description['planes']):
            member, locator = description['planes'][place]
            plane = _watch_vendor_plane(handles, folder, member, locator)
            if plane.ndim != 2 or plane.size == 0 or (shape is not None
                                                      and plane.shape != shape):
                raise ValueError(f'declared plane T{place[0] + 1} Z{place[1] + 1} '
                                 f'C{place[2] + 1} does not read whole')
            shape = plane.shape
            yield place, member, plane
    finally:
        for handle in handles.values():
            handle.close()


def _watch_vendor_fits(sizes, mode):
    """Whether declared T and Z sizes fit a vendor watch mode."""
    times, planes = sizes.get('T', 1), sizes.get('Z', 1)
    return {'timelapse': times >= 2, 'volume': planes >= 2 and times == 1,
            'series': times >= 2 and planes >= 2}[mode]


def _watch_described_unreadable(folder, description, mode):
    """Why a described vendor field is not complete, or None.

    Every declared plane is decoded one at a time, so memory stays at one plane.

    :param folder: directory holding the field's members.
    :param description: field description of :func:`_watch_vendor_field`.
    :param mode: vendor watch mode of :func:`_watch_vendor_layout`.
    :returns: None when every declared plane reads whole, else the reason.
    """
    from .cancellation import PipelineCancelled, checkpoint

    if description['reason'] is not None:
        return description['reason']
    sizes = description['sizes']
    if not _watch_vendor_fits(sizes, mode):
        return (f"declared sizes T{sizes['T']} Z{sizes['Z']} C{sizes['C']} do not fit "
                f'the {mode} watch mode')
    try:
        for _plane in _watch_vendor_planes(folder, description):
            checkpoint()
    except PipelineCancelled:
        raise
    except Exception as exc:
        return f'{type(exc).__name__}: {exc}'
    return None


def _watch_described_stage(field_dir, snapshot_dir, description, mode, settings):
    """Split a described field's private copies into exact Convert-named planes.

    The container or companion copy is described again, so the planes come
    only from the private snapshot.

    :param field_dir: private field directory.
    :param snapshot_dir: the field's ``.watch_vendor`` copies.
    :param description: the field description taken when it became ready.
    :param mode: vendor watch mode of :func:`_watch_vendor_layout`.
    :param settings: watch settings with zero-based selected channels.
    :returns: ``(plane SHA256 by name, plan)`` of :func:`_watch_vendor_emit`.
    :raises ValueError: when the copy no longer describes the same field.
    """
    unit = description['unit']
    relative = os.path.join(description['folder'], unit)
    again = [field for field in _watch_vendor_describe(os.path.join(snapshot_dir, unit),
                                                       relative)
             if field['key'] == description['key']]
    if (len(again) != 1 or again[0]['planes'] != description['planes']
            or again[0]['sizes'] != description['sizes'] or again[0]['reason'] is not None):
        raise ValueError('the private copy no longer describes this field.')
    return _watch_vendor_emit(
        field_dir, mode, settings,
        (description['plate'], description['well'], description['field']),
        description['sizes'], _watch_vendor_planes(snapshot_dir, description))


def _watch_vendor_groups(context, now):
    """Group the seen files of a vendor watch into fields.

    Containers (ND2, CZI, LIF) and companions (Micro-Manager ``metadata.txt``,
    ``*.companion.ome``, Harmony ``Index.xml``) are described once they have
    settled; each position or image is one field whose members are the
    companion and the planes it lists. TIFFs beside a companion are read only
    through it. Every other TIFF is one self-describing stack.

    :param context: the watch state of :func:`_watch_folder_and_analyse`.
    :param now: the current time.
    :returns: ``{field key: [(relative name, None), ...]}``. Descriptions of
        the described fields are left in ``context['vendor_fields']``.
    :raises ValueError: when a CellVoyager per-plane file has no companion.
    """
    from .cancellation import PipelineCancelled
    from .qt.i18n import tr

    seen, src = context['seen'], context['src']
    cache = context.setdefault('vendor_units', {})
    described, groups, owners = {}, {}, {}
    units = sorted(name for name in seen if _watch_companion_kind(name)
                   or name.lower().endswith(_WATCH_CONTAINER_SUFFIXES))
    companion_dirs = {os.path.dirname(name) for name in units if _watch_companion_kind(name)}
    claimed = set()
    for name in units:
        folder = os.path.dirname(name)
        identity = seen[name].get('identity')
        cached = cache.get(name)
        if now - seen[name]['changed'] < context['settle']:
            fields, reason = None, 'still changing'
        elif cached is not None and cached[0] == identity:
            fields, reason = cached[1], cached[2]
        else:
            try:
                fields, reason = _watch_vendor_describe(os.path.join(src, name), name), None
            except PipelineCancelled:
                raise
            except Exception as exc:
                fields, reason = None, f'{type(exc).__name__}: {exc}'
            cache[name] = (identity, fields, reason)
        if fields is None:
            stem = os.path.splitext(name)[0] if not _watch_companion_kind(name) else name
            fields = [{'kind': 'unit', 'unit': os.path.basename(name),
                       'key': _watch_vendor_token(stem), 'plate': None, 'well': None,
                       'field': None, 'sizes': {}, 'planes': {},
                       'members': [os.path.basename(name)], 'reason': reason}]
        for field in fields:
            field = dict(field, folder=folder)
            members = [f'{folder}/{member}' if folder else member
                       for member in field['members']]
            claimed.update(members)
            present = [member for member in members if member in seen]
            if field['reason'] is None and len(present) != len(members):
                field['reason'] = (f'{len(present) - 1} of {len(members) - 1} declared '
                                   'plane files are present')
            key = field['key']
            if key in owners and owners[key] != name:
                field['reason'] = described[key]['reason'] = tr(
                    'two acquisitions give the field key {key}; rename one',
                    key=key)
                groups[key] = sorted(set(groups[key]) | {(member, None) for member in present})
                continue
            owners[key] = name
            described[key] = field
            groups[key] = [(member, None) for member in present]
    for name in sorted(seen):
        if name in claimed or name.lower().endswith(_WATCH_CONTAINER_SUFFIXES):
            continue
        if os.path.dirname(name) in companion_dirs:
            warning = ('unlisted', name)
            if warning not in context['warned']:
                context['warned'].add(warning)
                print(tr('watch_folder: {name} sits beside an acquisition companion '
                         'that does not list it; it is not analysed.', name=name))
            continue
        if _watch_field_of(name, context['settings'], context['patterns'])[1] is not None:
            raise ValueError(f'watch_folder: {name} is one plane of a per-plane '
                             'series; per-plane T/Z series need a companion (metadata.txt, '
                             '*.companion.ome or Index.xml) or a fixed Convert map '
                             '(conversion_map.csv) declaring every plane before '
                             'the watch starts. Existing results are preserved.')
        groups.setdefault(_watch_vendor_key(name), []).append((name, None))
    for key in [key for key in described if key in groups and any(
            member not in claimed for member, _channel in groups[key])]:
        described[key]['reason'] = tr('two acquisitions give the field key {key}; '
                                      'rename one', key=key)
    context['vendor_fields'] = described
    context['vendor_groups'] = sorted(groups)
    return groups


def _watch_check_map(context):
    """Stop before processing if the bound map is changed, removed or introduced.

    :param context: watch state containing src and the initial map_sha256.
    :returns: None when the current metadata matches the initial snapshot.
    :raises ValueError: when that snapshot no longer describes the folder.
    """
    import hashlib

    data = _watch_map_bytes(context['src'])
    digest = hashlib.sha256(data).hexdigest() if data is not None else None
    if digest != context.get('map_sha256'):
        raise ValueError('watch_folder: conversion_map.csv changed since this watch '
                         'started; stop conversion and use a separate watch workspace '
                         'for a different map. Existing results are preserved.')


def _watch_unreadable(path):
    """Why an image cannot be read yet, or None when it reads whole.

    TIFFs are decoded in full and PNG, JPEG and BMP files are loaded, so a
    file whose writer has not finished fails here. Other formats are opened
    and read to their last byte.

    :param path: the image file.
    :returns: None, or the error text.
    """
    extension = os.path.splitext(path)[1].lower()
    try:
        if extension in ('.tif', '.tiff'):
            import tifffile

            if tifffile.imread(path).size == 0:
                return 'TIFF contains no readable image pixels'
        elif extension in ('.png', '.jpg', '.jpeg', '.bmp'):
            from PIL import Image

            with Image.open(path) as image:
                image.load()
        else:
            with open(path, 'rb') as handle:
                handle.seek(0, os.SEEK_END)
                if handle.tell():
                    handle.seek(-1, os.SEEK_END)
                    handle.read(1)
    except Exception as exc:
        return f'{type(exc).__name__}: {exc}'
    return None


def _watch_images(src, companions=False):
    """List relative acquisition image paths without following output trees.

    Hidden entries, symbolic links and spaCR's generated folders are pruned.
    Relative paths keep nested file identity in the watch ledger; filename
    metadata is still parsed from the basename, not guessed from directories.

    :param src: the watched folder.
    :param companions: also list acquisition companions of
        :func:`_watch_companion_kind`.
    :returns: relative image paths, sorted; root-level names stay unchanged.
    """
    from .cancellation import checkpoint

    names = []
    for directory, folders, files in os.walk(src, followlinks=False):
        checkpoint()
        folders[:] = sorted(folder for folder in folders
                            if not folder.startswith('.')
                            and folder.lower() not in _WATCH_OUTPUT_DIRS
                            and not folder.lower().endswith('_mask_stack')
                            and not os.path.islink(os.path.join(directory, folder)))
        for name in files:
            path = os.path.join(directory, name)
            if (not name.startswith('.') and (name.lower().endswith(_WATCH_SUFFIXES)
                                              or (companions and _watch_companion_kind(name)))
                    and not os.path.islink(path) and os.path.isfile(path)):
                names.append(os.path.relpath(path, src).replace(os.sep, '/'))
    return sorted(names)


def _watch_load_ledger(path, src):
    """Read the watch record, or start an empty one.

    A record that cannot be parsed is moved aside to ``<path>.unreadable``
    and a new one is started.

    :param path: the ``watch_ledger.json`` path.
    :param src: the watched folder, stored in a new record.
    :returns: the record dict with a ``fields`` mapping.
    """
    import json

    try:
        with open(path, encoding='utf-8') as handle:
            ledger = json.load(handle)
    except FileNotFoundError:
        ledger = None
    except (OSError, ValueError) as exc:
        broken = f'{path}.unreadable'
        os.replace(path, broken)
        print(f'watch_folder: the record {path} could not be read ({exc}); '
              f'it was moved to {broken} and a new record was started.')
        ledger = None
    if not isinstance(ledger, dict) or not isinstance(ledger.get('fields'), dict):
        ledger = {'src': src, 'fields': {}}
    if os.name == 'nt':
        for entry in ledger['fields'].values():
            if isinstance(entry, dict):
                _watch_migrate_windows_entry(entry, src)
    return ledger


def _watch_portable_keys(mapping):
    """``mapping`` with ``\\``-separated relative-path keys as ``/``-separated ones.

    :param mapping: a ledger mapping keyed by relative paths, or anything else.
    :returns: the mapping with portable keys; anything that is not a dict, unchanged.
    """
    if not isinstance(mapping, dict):
        return mapping
    return {key.replace('\\', '/') if isinstance(key, str) else key: value
            for key, value in mapping.items()}


def _watch_migrate_windows_entry(entry, src):
    """Bring one field written by an older Windows build to today's ledger form.

    Older Windows builds keyed files by native ``\\`` relative paths and
    recorded ``st_ctime``, which Windows reports as the creation time, where
    the watcher now records the NTFS change time. Each done field then read
    as changed on every run and was never analysed again. A key is respelled
    with ``/``, and an identity whose device, inode, size and modification
    time still match, and whose change time is the file's creation time, takes
    the file's present identity. A file that really changed still differs.

    :param entry: one field of the ledger, updated in place.
    :param src: the watched folder the keys are relative to.
    """
    for key in ('files', 'snapshot_sha256', 'source_identity'):
        if key in entry:
            entry[key] = _watch_portable_keys(entry[key])
    checkpoint = entry.get('collection_checkpoint')
    if isinstance(checkpoint, dict):
        for key, value in list(checkpoint.items()):
            checkpoint[key] = _watch_portable_keys(value)
    identities = entry.get('source_identity')
    if not isinstance(identities, dict):
        return
    for name, recorded in list(identities.items()):
        if not (isinstance(recorded, list) and len(recorded) == 5):
            continue
        path = os.path.join(src, *name.split('/'))
        try:
            info = os.stat(path, follow_symlinks=False)
        except OSError:
            continue
        if (recorded[:4] == [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns]
                and recorded[4] == info.st_ctime_ns):
            current = _watch_file_identity(path)
            if current is not None:
                identities[name] = current


def _watch_save_ledger(path, ledger):
    """Write the watch record atomically.

    :param path: the ``watch_ledger.json`` path.
    :param ledger: the record dict.
    """
    import json

    partial = f'{path}.partial'
    with open(partial, 'w', encoding='utf-8') as handle:
        json.dump(ledger, handle, indent=1, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(partial, path)


def _watch_link(source, target):
    """Hard-link ``source`` to ``target``, copying when a link is refused.

    :param source: the existing file.
    :param target: the new path.
    """
    import shutil

    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def _watch_measure_settings(settings):
    """The Measure settings a watch run measures every field with.

    :param settings: the watch run settings. ``watch_measure_settings`` names
        a saved Measure settings file; blank uses Measure's defaults with the
        run's ``channels``.
    :returns: the Measure settings dict, without ``src``. Measure fills in
        its own defaults, and the mask planes from the field's merged layout.
    """
    path = str(settings.get('watch_measure_settings') or '').strip()
    measure = {}
    if path:
        from .cli import load_settings_file

        measure = dict(load_settings_file(os.path.expanduser(path)))
    else:
        measure['channels'] = settings.get('channels')
    if _watch_truthy(settings.get('timelapse', False)):
        if 'timelapse' in measure and not _watch_truthy(measure['timelapse']):
            raise ValueError('watch_folder: Measure settings must enable timelapse '
                             'for a mapped field series.')
        measure['timelapse'] = True
    measure.pop('src', None)
    return measure


def _watch_image_format(field_dir, settings):
    """The format a watch run keeps one field's images and masks in.

    Fields go to the project's ``fov.ome.zarr`` (NGFF 0.6) and their tables
    to the spaCR store, exactly as a batch run keeps them. ``'npy'`` is kept
    for a run that asks for it by name (``mask_image_format='npy'``, which
    older watch projects carry) and for the field kinds whose staging is
    still built on ``stack/`` and ``masks/`` working folders: native Z/T
    volumes, time-lapse and Z-stack fields. The staging folder of such a
    field is a ``v1`` project, because a ``v2`` project holds no ``.npy``.

    :param field_dir: the field's staging folder.
    :param settings: the watch run settings.
    :returns: ``'ome-zarr'``, ``'npy'`` or ``'tiff'``.
    """
    from .settings import SETTINGS_VERSION_KEY

    stamp = settings.get(SETTINGS_VERSION_KEY)
    if stamp is not None and not isinstance(stamp, bool) and str(stamp).strip().isdigit():
        settings = dict(settings)
        _watch_replay_format(settings, int(str(stamp).strip()))
    chosen = str(settings.get('mask_image_format') or 'ome-zarr').strip().lower()
    if chosen != 'ome-zarr':
        return chosen
    if (any(_watch_truthy(settings.get(key, False))
            for key in ('timelapse', 'z_stack', 't_stack'))
            or str(settings.get('watch_normalization_pool') or 'per_field') != 'per_field'
            or any(os.path.exists(os.path.join(field_dir, name))
                   for name in ('conversion_map.csv', '.watch_planar'))):
        return 'npy'
    return 'ome-zarr'


def _watch_analyse_field(field_dir, settings):
    """Run the chosen pipeline on one field's folder.

    Make Masks runs on ``field_dir`` exactly as a batch run would on a plate
    folder holding only this field. The later pipeline choices run Measure,
    then optionally apply a pretrained CV model to its measured objects.

    :param field_dir: a folder holding the field's image files.
    :param settings: the watch run settings.
    :raises RuntimeError: when a step leaves no output behind.
    """
    run = {key: value for key, value in settings.items()
           if not str(key).startswith('watch_')}
    run.update(src=field_dir, consolidate=False, dry_run=False, test_mode=False)
    image_format = _watch_image_format(field_dir, settings)
    run.update(mask_image_format=image_format)
    if image_format != 'ome-zarr':
        run['output_layout'] = 'v1'
    if _watch_truthy(run.get('t_stack', False)):
        run.update(keep_intermediate=True)
    preprocess_generate_masks(run)
    merged = _layout_merged_dir(field_dir)
    if image_format == 'ome-zarr':
        from .image_store import _list_fields

        if _list_fields(os.path.join(field_dir, 'fov.ome.zarr')):
            merged = field_dir
        elif not os.path.isdir(merged) or not _overlay_candidates(merged):
            raise RuntimeError('Make Masks wrote no merged stack (fov.ome.zarr or '
                               'merged/) for this field; the log above says why.')
    elif not os.path.isdir(merged) or not _overlay_candidates(merged):
        raise RuntimeError('Make Masks wrote no merged stack for this field; '
                           'the log above says why.')
    pipeline = str(settings.get('watch_pipeline') or 'mask')
    if pipeline == 'mask':
        return
    from .measure import measure_crop

    from copy import deepcopy

    measure = (deepcopy(settings['watch_measure_snapshot'])
               if 'watch_measure_snapshot' in settings
               else _watch_measure_settings(settings))
    measure['src'] = merged
    if pipeline == 'mask_measure_classify':
        measure['save_png'] = True
    measure_crop(measure)
    from .measurement_store import exists as _measurements_exist
    if not _measurements_exist(os.path.join(field_dir, 'measurements',
                                            'measurements.db')):
        raise RuntimeError('Measure wrote no measurements for this field; '
                           'the log above says why.')
    if pipeline == 'mask_measure_classify':
        from .classify import classify

        classify_settings = deepcopy(settings['watch_classify_snapshot'])
        classify_settings['src'] = field_dir
        classify(classify_settings)
        from .crop_store import crop_predictions

        predicted = crop_predictions(field_dir)
        if (predicted is None or not {'pred', 'cv_predictions'} <= set(predicted.columns)
                or not (predicted['pred'].notna() & predicted['cv_predictions'].notna()).any()):
            raise RuntimeError('Classify wrote no CV predictions to this field; '
                               'check the model and measured objects.')


def _watch_measure_recipe(settings):
    """Capture Measure input settings and hash their canonical JSON content.

    The source folder is excluded by the existing settings loader. Each field
    receives its own copy, so later file edits or downstream mutations cannot
    change the recipe of an active watch. Only the digest is stored in the
    ledger; this avoids duplicating potentially sensitive settings values.

    :param settings: watch settings naming a Measure file or default channels.
    :returns: independent settings dictionary and SHA256 of its JSON content.
    :raises ValueError: when settings cannot be represented as finite JSON.
    """
    import hashlib
    import json
    from copy import deepcopy

    recipe = deepcopy(_watch_measure_settings(settings))
    try:
        encoded = json.dumps(recipe, sort_keys=True, separators=(',', ':'),
                             ensure_ascii=False, allow_nan=False).encode('utf-8')
    except (TypeError, ValueError) as exc:
        raise ValueError('watch_folder: Measure settings must contain finite '
                         'JSON-compatible values for a reproducible recipe.') from exc
    return recipe, hashlib.sha256(encoded).hexdigest()


def _watch_mask_recipe(settings):
    """Freeze the effective Mask inputs and fingerprint them for watch resumes.

    Watch timing and source paths do not change the per-field Mask recipe.
    The three output/control switches below are forced by the field adapter,
    so their caller-supplied values do not change its result either.
    """
    import hashlib
    import json
    from copy import deepcopy

    recipe = {key: value for key, value in settings.items()
              if not str(key).startswith('watch_') and key != 'src'}
    recipe.update(consolidate=False, dry_run=False, test_mode=False)
    if _watch_truthy(settings.get('t_stack', False)):
        recipe.update(keep_intermediate=True)
    recipe = deepcopy(recipe)
    try:
        encoded = json.dumps(recipe, sort_keys=True, separators=(',', ':'),
                             ensure_ascii=False, allow_nan=False).encode('utf-8')
    except (TypeError, ValueError) as exc:
        raise ValueError('watch_folder: Mask settings must contain finite '
                         'JSON-compatible values for a reproducible recipe.') from exc
    return recipe, hashlib.sha256(encoded).hexdigest()


def _watch_classify_recipe(settings):
    """Freeze a saved CV inference recipe and bind its model file by content.

    Watch fields are independent, so fitting an ML or CV model separately on
    each incoming field would not reproduce one fitted plate model. This path
    accepts inference from a previously trained CV checkpoint only.
    """
    import hashlib
    import json
    from copy import deepcopy

    from .cli import load_settings_file

    path = str(settings.get('watch_classify_settings') or '').strip()
    if not path:
        raise ValueError('watch_folder: watch_classify_settings must name a '
                         'saved Classify settings file for CV inference.')
    recipe = deepcopy(dict(load_settings_file(os.path.expanduser(path))))
    if str(recipe.get('classifier_family') or 'cv').strip().lower() != 'cv':
        raise ValueError('watch_folder: live Classify requires the CV family '
                         'with a previously trained model.')
    if (any(_watch_truthy(recipe.get(key, False)) for key in
            ('train', 'test', 'generate_training_dataset')) or
            not _watch_truthy(recipe.get('apply_model_to_dataset', False)) or
            str(recipe.get('crop_source') or '').strip().lower() != 'merged'):
        raise ValueError('watch_folder: live Classify requires train, test and '
                         'generate_training_dataset off, apply_model_to_dataset '
                         'on and crop_source merged.')
    source = os.path.abspath(os.path.expanduser(str(recipe.get('model_path') or '')))
    if _watch_file_identity(source) is None:
        raise ValueError('watch_folder: Classify model_path must name a regular '
                         'pretrained checkpoint file.')
    model_sha256 = _watch_artifact_sha256(source)
    recipe.pop('src', None)
    recipe['classifier_family'] = 'cv'
    recipe['train'] = False
    recipe['test'] = False
    recipe['generate_training_dataset'] = False
    recipe['apply_model_to_dataset'] = True
    recipe['crop_source'] = 'merged'
    recipe['tar_path'] = ''
    recipe['model_path'] = source
    fingerprint = {**recipe, 'model_path': model_sha256}
    try:
        encoded = json.dumps(fingerprint, sort_keys=True, separators=(',', ':'),
                             ensure_ascii=False, allow_nan=False).encode('utf-8')
    except (TypeError, ValueError) as exc:
        raise ValueError('watch_folder: Classify settings must contain finite '
                         'JSON-compatible values for a reproducible recipe.') from exc
    return recipe, hashlib.sha256(encoded).hexdigest(), model_sha256


def _watch_classify_model_snapshot(work, source, digest):
    """Keep the verified checkpoint immutable for every field in this watch."""
    folder = os.path.join(work, '.watch_classify')
    target = os.path.join(folder, f'{digest}.pt')
    if os.path.lexists(target):
        if _watch_artifact_sha256(target) != digest:
            raise ValueError('watch_folder: the saved Classify model snapshot '
                             'changed; existing results are preserved.')
        return target
    os.makedirs(folder, exist_ok=True)
    partial = target + '.partial'
    if os.path.lexists(partial):
        os.unlink(partial)
    expected = _watch_file_identity(source)
    try:
        copied = _watch_copy_snapshot(source, partial, expected)
        if copied != digest:
            raise ValueError('watch_folder: the Classify model changed while '
                             'being copied; existing results are preserved.')
        os.replace(partial, target)
    finally:
        if os.path.lexists(partial):
            os.unlink(partial)
    return target


def _watch_quote(name):
    """Quote a table or column name for SQLite.

    :param name: the name.
    :returns: the name in double quotes, inner quotes doubled.
    """
    return '"' + str(name).replace('"', '""') + '"'


def _watch_merge_database(field_db, combined_db, key):
    """Append one field's measurement tables to the combined database once.

    Every table of ``field_db`` is created in ``combined_db`` when missing,
    widened by any column it lacks, and given the field's rows. The field is
    recorded in the ``spacr_watch_fields`` table in the same transaction, so
    a field is appended exactly once even when the watch stops between the
    append and its record.

    :param field_db: the field's ``measurements.db``.
    :param combined_db: the combined ``measurements.db``.
    :param key: the field key recorded with the rows.
    :returns: True when rows were appended, False when the field was there.

    A field that Measure wrote as a spaCR store (``field_db`` its
    measurements folder or snapshot) is appended to the watch folder's store
    by :func:`_watch_merge_store`.
    """
    import sqlite3

    if os.path.isdir(field_db):
        return _watch_merge_store(field_db, os.path.dirname(combined_db), key)
    quote = _watch_quote
    _watch_refuse_mixed_definitions(field_db, combined_db)
    os.makedirs(os.path.dirname(combined_db), exist_ok=True)
    connection = sqlite3.connect(combined_db, timeout=30, isolation_level=None)
    try:
        connection.execute('CREATE TABLE IF NOT EXISTS spacr_watch_fields '
                           '(field TEXT PRIMARY KEY, merged_at REAL)')
        if connection.execute('SELECT 1 FROM spacr_watch_fields WHERE field = ?',
                              (key,)).fetchone():
            return False
        connection.execute('ATTACH DATABASE ? AS field_db', (field_db,))
        try:
            connection.execute('BEGIN IMMEDIATE')
            try:
                tables = connection.execute(
                    "SELECT name, sql FROM field_db.sqlite_master "
                    "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' "
                    "ORDER BY name").fetchall()
                for name, sql in tables:
                    columns = [row[1] for row in connection.execute(
                        f'PRAGMA field_db.table_info({quote(name)})')]
                    present = [row[1] for row in connection.execute(
                        f'PRAGMA main.table_info({quote(name)})')]
                    if not present:
                        connection.execute(sql)
                    for column in columns:
                        if present and column not in present:
                            connection.execute(
                                f'ALTER TABLE main.{quote(name)} '
                                f'ADD COLUMN {quote(column)}')
                    listed = ', '.join(quote(column) for column in columns)
                    connection.execute(
                        f'INSERT OR IGNORE INTO main.{quote(name)} ({listed}) '
                        f'SELECT {listed} FROM field_db.{quote(name)}')
                connection.execute(
                    'INSERT INTO spacr_watch_fields VALUES (?, ?)',
                    (key, time.time()))
                connection.execute('COMMIT')
            except BaseException:
                connection.execute('ROLLBACK')
                raise
        finally:
            connection.execute('DETACH DATABASE field_db')
    finally:
        connection.close()
    return True


def _watch_refuse_mixed_definitions(field_db, combined_db):
    """Refuse to append a field measured with other feature definitions than the watch folder's rows.

    :param field_db: the field's ``measurements.db`` path (absent for a store).
    :param combined_db: the combined ``measurements.db`` path, likewise.
    :raises spacr.utils.MeasurementUnitsMismatch: when an object table of the
        combined project holds rows of other definitions.
    """
    from . import schema
    from .utils import (_assert_feature_definitions_compatible,
                        _stored_feature_definitions)

    for table in schema.CANONICAL_OBJECT_TABLES:
        for definitions in sorted(_stored_feature_definitions(field_db, table)):
            _assert_feature_definitions_compatible(combined_db, table, definitions)


def _watch_merge_store(field_project, combined, key):
    """Append one field's store tables to the watch folder's store once.

    The store form of :func:`_watch_merge_database`: every table of the
    field's store (or its snapshot) is added to the combined store through
    :func:`spacr.measurement_store.write_rows`, and the field is recorded in
    ``spacr_watch_fields``; a recorded field is not appended again.

    :param field_project: the field's measurements folder, or its snapshot.
    :param combined: the watch folder's measurements folder.
    :param key: the field key recorded with the rows.
    :returns: True when rows were appended, False when the field was there.
    """
    import pandas as pd

    from . import store
    from .measurement_store import (ensure_store, read, tables, write_rows)
    from .ports import run_db_path

    combined_db = os.path.join(combined, 'measurements.db')
    ensure_store(combined_db)
    done = read(combined_db, 'spacr_watch_fields')
    if len(done) and key in set(done['field'].astype(str)):
        return False
    _watch_refuse_mixed_definitions(run_db_path(field_project), combined_db)
    with store.open(field_project, verify='none') as opened:
        names = [t for t in tables(os.path.join(field_project, 'measurements.db'))
                 if t != 'spacr_watch_fields']
        frames = {name: opened.query(table=name) for name in names}
    with store._collecting() as parts:
        for name, frame in frames.items():
            frame = frame.drop(columns=[c for c in ('crop_store', 'crop_index')
                                        if c in frame.columns
                                        and frame[c].isna().all()])
            if len(frame):
                write_rows(combined, name, frame, register=False)
        write_rows(combined, 'spacr_watch_fields', pd.DataFrame(
            [{'field': str(key), 'merged_at': time.time()}]), register=False)
    store._register_parts(combined, parts)
    return True


def _watch_collect_fields(field_dir, work):
    """Append one analysed field's images and masks to the watch project store.

    The field's own ``fov.ome.zarr`` (written by Make Masks, closed before
    this runs) is copied into ``<work>/fov.ome.zarr`` through
    :class:`spacr.image_store.PlateWriter`: the ledger is refreshed first
    (another process may have committed fields), a field already committed
    is left alone, and a field a killed run left half
    written is written again whole. Pixels and labels are copied exactly.

    :param field_dir: the field's staging folder.
    :param work: the ``spacr_watch`` folder.
    :returns: the store keys written now.
    """
    import json

    from .image_store import PlateWriter, read_image, read_labels

    source = os.path.join(field_dir, 'fov.ome.zarr')
    with open(os.path.join(source, 'zarr.json'), encoding='utf-8') as handle:
        attributes = json.load(handle).get('attributes', {})
    plate = attributes['ome']['plate']['name']
    entries = {}
    with open(os.path.join(source, 'spacr_commits.jsonl'), encoding='utf-8') as handle:
        for line in handle:
            if line.strip():
                entry = json.loads(line)
                entries[entry['key']] = entry
    names = None
    for entry in entries.values():
        if entry.get('image'):
            with open(os.path.join(source, *entry['key'].split('/'), 'zarr.json'),
                      encoding='utf-8') as handle:
                channels = (json.load(handle).get('attributes', {}).get('ome', {})
                            .get('omero', {}).get('channels') or [])
            names = [str(item.get('label')) for item in channels] or None
            break
    writer = PlateWriter(work, plate, store_path=os.path.join(work, 'fov.ome.zarr'),
                         shards=True, channel_names=names,
                         attributes=attributes.get('spacr') or None)
    writer.refresh()
    written = []
    for key, entry in sorted(entries.items()):
        well, field = entry['well'], entry['field']
        if writer.committed(well, field):
            continue
        sets = entry.get('label_sets') or {}
        in_sets = {name for value in sets.values() for name in value.get('labels', [])}
        labels = {name: read_labels(source, name, key=key)
                  for name in entry.get('labels', []) if name not in in_sets}
        image = read_image(source, key=key) if entry.get('image') else None
        record = {name: value for name, value in entry.items()
                  if name not in ('key', 'well', 'field', 'labels', 'image',
                                  'label_sets', 'axes', 'label_axes')}
        writer.write_field(well, field, image, labels, record=record,
                           axes=entry.get('axes'), label_axes=entry.get('label_axes'))
        for set_name, value in sorted(sets.items()):
            writer.commit_labels(
                well, field,
                {name: read_labels(source, name, key=key) for name in value['labels']},
                set_name=set_name,
                record={k: v for k, v in value.items() if k != 'labels'},
                label_axes=entry.get('label_axes'))
        written.append(key)
    writer.refresh()
    return written


def _watch_collect(field_dir, work, key, database_snapshot=None):
    """Gather one analysed field into the watch folder's combined outputs.

    The field's merged files and flat track CSVs are linked into their
    combined folders, and its measurement tables are appended to the
    combined database. The result has the layout of an analysed batch plate.

    :param field_dir: the analysed field's folder.
    :param work: the ``spacr_watch`` folder.
    :param key: the field key.
    :param database_snapshot: optional closed SQLite snapshot captured after analysis.
    """
    if os.path.isfile(os.path.join(field_dir, 'fov.ome.zarr', 'spacr_commits.jsonl')):
        _watch_collect_fields(field_dir, work)
    merged = _layout_merged_dir(field_dir)
    if os.path.isdir(merged):
        target = _layout_merged_dir(work)
        os.makedirs(target, exist_ok=True)
        for name in sorted(os.listdir(merged)):
            source = os.path.join(merged, name)
            destination = os.path.join(target, name)
            if os.path.isfile(source) and not os.path.exists(destination):
                _watch_link(source, destination)
    tracks = os.path.join(field_dir, 'tracks')
    if os.path.isdir(tracks):
        target = os.path.join(work, 'tracks')
        os.makedirs(target, exist_ok=True)
        for name in sorted(os.listdir(tracks)):
            if not name.endswith('.csv'):
                continue
            source = os.path.join(tracks, name)
            destination = os.path.join(target, name)
            if os.path.isfile(source) and not os.path.exists(destination):
                _watch_link(source, destination)
    field_db = database_snapshot or os.path.join(field_dir, 'measurements', 'measurements.db')
    if database_snapshot is not None and not os.path.exists(field_db):
        raise ValueError('Collection database snapshot disappeared before append.')
    from .measurement_store import legacy_database as _legacy_database
    store_source = (field_db if os.path.isdir(field_db) else
                    os.path.dirname(field_db)
                    if _legacy_database(field_db) is None else None)
    if store_source is not None and os.path.isfile(os.path.join(store_source,
                                                                'spacr.duckdb')):
        _watch_merge_database(
            store_source, os.path.join(work, 'measurements', 'measurements.db'),
            key)
    elif os.path.exists(field_db):
        _watch_merge_database(
            field_db, os.path.join(work, 'measurements', 'measurements.db'),
            key)


def _watch_artifact_sha256(path):
    """Hash one stable regular output with cancellable, bounded reads.

    :param path: staged or combined artifact; final-component links are refused.
    :returns: SHA256 of verified bytes.
    :raises ValueError: when an artifact is missing, nonregular or changes.
    """
    import hashlib
    from .cancellation import checkpoint

    identity = _watch_file_identity(path)
    if identity is None:
        raise ValueError(f'Collection artifact is missing or unsafe: {path}')
    flags = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        raise ValueError(f'Collection artifact cannot be opened: {path}') from exc
    with os.fdopen(descriptor, 'rb') as handle:
        info = os.fstat(handle.fileno())
        if _watch_stat_identity(info, descriptor=handle.fileno()) != identity:
            raise ValueError(f'Collection artifact changed before hashing: {path}')
        digest, size = hashlib.sha256(), 0
        while True:
            checkpoint()
            chunk = os.read(handle.fileno(), min(1024 * 1024, identity[2] - size + 1))
            if not chunk:
                break
            size += len(chunk)
            if size > identity[2]:
                raise ValueError(f'Collection artifact grew while hashing: {path}')
            digest.update(chunk)
        if size != identity[2] or _watch_file_identity(path) != identity:
            raise ValueError(f'Collection artifact changed while hashing: {path}')
    return digest.hexdigest()


def _watch_collection_artifacts(field_dir, *, volume_plan=None,
                                snapshots=None, derived=None,
                                native_series_plan=None, vendor=None):
    """Fingerprint outputs and native-volume inputs at the collection boundary.

    :param field_dir: completed field staging directory.
    :param volume_plan: expected source and derived names for a native Z field.
    :param snapshots: source-plane SHA256 values recorded before analysis.
    :param derived: assembled-volume SHA256 values recorded before analysis.
    :param native_series_plan: exact native T-by-Z source and output inventory.
    :param vendor: SHA256 of the private vendor stack copy each derived plane
        was split from, when the field came from a self-describing stack.
    :returns: relative artifact paths mapped to SHA256 values.
    :raises ValueError: when no usable outputs exist or an output is unsafe.
    """
    artifacts = {}
    if vendor is not None:
        copies = os.path.join(field_dir, '.watch_vendor')
        if os.path.islink(copies) or not os.path.isdir(copies) or set(
                os.listdir(copies)) != set(vendor):
            raise ValueError('Collection vendor stack copy is missing or unsafe.')
        for name in sorted(vendor):
            relative = f'.watch_vendor/{name}'
            artifacts[relative] = _watch_artifact_sha256(os.path.join(field_dir, relative))
            if artifacts[relative] != vendor[name]:
                raise ValueError('Collection vendor stack copy changed after its snapshot.')
    planar = os.path.join(field_dir, '.watch_planar')
    if volume_plan is not None and os.path.lexists(planar):
        if os.path.islink(planar) or not os.path.isdir(planar):
            raise ValueError('Collection planar snapshots must be a regular directory.')
        for name in sorted(os.listdir(planar)):
            relative = f'.watch_planar/{name}'
            artifacts[relative] = _watch_artifact_sha256(os.path.join(field_dir, relative))
        for name in sorted(os.listdir(field_dir)):
            if name.lower().endswith(('.tif', '.tiff')):
                artifacts[name] = _watch_artifact_sha256(os.path.join(field_dir, name))
    if volume_plan is not None:
        source_names = {name for _output, names in volume_plan for name in names}
        volume_names = {output for output, _names in volume_plan}
        source_hashes = {name: artifacts.get(f'.watch_planar/{name}')
                         for name in source_names}
        volume_hashes = {name: artifacts.get(name) for name in volume_names}
        if (set(os.listdir(planar)) if os.path.isdir(planar) and not os.path.islink(planar)
                else set()) != source_names or {
                    name for name in os.listdir(field_dir)
                    if name.lower().endswith(('.tif', '.tiff'))} != volume_names:
            raise ValueError('Collection native Z input inventory differs from '
                             'the fixed conversion map.')
        expected_snapshots = ({os.path.basename(name): digest
                               for name, digest in snapshots.items()}
                              if isinstance(snapshots, dict) else snapshots)
        if source_hashes != expected_snapshots or volume_hashes != derived:
            raise ValueError('Collection native Z inputs changed after the '
                             'field snapshot or volume assembly.')
    if native_series_plan is not None:
        import json

        names = set(native_series_plan['names'])
        sources = {name for name in os.listdir(field_dir)
                   if name.lower().endswith(('.tif', '.tiff'))}
        if sources != names:
            raise ValueError('Collection native series planes differ from the fixed map.')
        for name in sorted(names):
            artifacts[name] = _watch_artifact_sha256(os.path.join(field_dir, name))
        if {name: artifacts[name] for name in names} != snapshots:
            raise ValueError('Collection native series planes changed after snapshot.')
        artifacts['conversion_map.csv'] = _watch_artifact_sha256(
            os.path.join(field_dir, 'conversion_map.csv'))
        if artifacts['conversion_map.csv'] != native_series_plan['map_sha256']:
            raise ValueError('Collection native series scoped map changed.')
        for folder, expected in (('stack', set(native_series_plan['stacks'])),
                                 ('masks', {native_series_plan['archive']})):
            directory = os.path.join(field_dir, folder)
            if os.path.islink(directory) or not os.path.isdir(directory):
                raise ValueError(f'Collection native series {folder} is unsafe or missing.')
            suffix = '.npy' if folder == 'stack' else '.npz'
            if {name for name in os.listdir(directory) if name.endswith(suffix)} != expected:
                raise ValueError(f'Collection native series {folder} inventory changed.')
            for root, directories, files in os.walk(directory, followlinks=False):
                if any(os.path.islink(os.path.join(root, name))
                       for name in directories):
                    raise ValueError(f'Collection native series {folder} contains a linked directory.')
                if folder == 'masks':
                    directories[:] = [name for name in directories
                                      if not name.startswith('.spacr-native-mask-')]
                for name in sorted(files):
                    path = os.path.join(root, name)
                    relative = os.path.relpath(path, field_dir).replace(os.sep, '/')
                    artifacts[relative] = _watch_artifact_sha256(path)
        receipt_path = os.path.join(_layout_dir(field_dir, 'stack'),
                                    '.spacr_volume_series_ingest.json')
        with open(receipt_path, encoding='utf-8') as handle:
            content = handle.read(16 * 1024 * 1024 + 1)
        if len(content) > 16 * 1024 * 1024:
            raise ValueError('Collection native series receipt exceeds 16 MiB.')
        receipt = json.loads(content)
        if (receipt.get('version') != 1 or receipt.get('axes') != 'TZYXC'
                or receipt.get('map_sha256') != native_series_plan['map_sha256']
                or set(receipt.get('inputs', {})) != names
                or any(receipt['inputs'][name].get('sha256') != snapshots[name]
                       for name in names)
                or set(receipt.get('stacks', {})) != set(native_series_plan['stacks'])
                or set(receipt.get('archives', {})) != {native_series_plan['archive']}):
            raise ValueError('Collection native series receipt disagrees with field inputs.')
        if any(receipt['stacks'][name] != artifacts[f'stack/{name}']
               for name in native_series_plan['stacks']) or (
                receipt['archives'][native_series_plan['archive']]
                != artifacts[f"masks/{native_series_plan['archive']}"]):
            raise ValueError('Collection native series receipt outputs changed.')
    input_count = len(artifacts)
    merged = _layout_merged_dir(field_dir)
    if os.path.isdir(merged):
        for name in sorted(os.listdir(merged)):
            relative = f'merged/{name}'
            artifacts[relative] = _watch_artifact_sha256(os.path.join(field_dir, relative))
    if native_series_plan is not None and {
            os.path.basename(name) for name in artifacts
            if os.path.dirname(name) == 'merged' and name.endswith('.npy')
            } != set(native_series_plan['stacks']):
        raise ValueError('Collection native series per-time merged inventory is incomplete.')
    field_store = os.path.join(field_dir, 'fov.ome.zarr')
    if os.path.isdir(field_store) and not os.path.islink(field_store):
        for folder, _dirs, files in os.walk(field_store, followlinks=False):
            for name in sorted(files):
                if name == '.spacr_commits.jsonl.lock':
                    continue
                path = os.path.join(folder, name)
                relative = os.path.relpath(path, field_dir).replace(os.sep, '/')
                artifacts[relative] = _watch_artifact_sha256(path)
    tracks = os.path.join(field_dir, 'tracks')
    if os.path.lexists(tracks) and (os.path.islink(tracks) or not os.path.isdir(tracks)):
        raise ValueError('Collection tracks output must be a regular directory.')
    if os.path.isdir(tracks):
        for name in sorted(os.listdir(tracks)):
            if name.endswith('.csv'):
                relative = f'tracks/{name}'
                artifacts[relative] = _watch_artifact_sha256(os.path.join(field_dir, relative))
    snapshot = os.path.join(field_dir, '.watch_collection', 'measurements')
    if os.path.isdir(snapshot):
        for folder, _dirs, files in os.walk(snapshot):
            for name in sorted(files):
                path = os.path.join(folder, name)
                relative = os.path.relpath(path, field_dir).replace(os.sep, '/')
                artifacts[relative] = _watch_artifact_sha256(path)
    relative = '.watch_collection/measurements.db'
    if os.path.lexists(os.path.join(field_dir, relative)):
        for suffix in ('-wal', '-journal', '-shm'):
            if os.path.lexists(os.path.join(field_dir, relative + suffix)):
                raise ValueError('Collection requires a closed, checkpointed SQLite '
                                 f'database without sidecars: {relative + suffix}')
        artifacts[relative] = _watch_artifact_sha256(os.path.join(field_dir, relative))
    if len(artifacts) == input_count:
        raise ValueError('Collection has no completed analysis artifacts to preserve.')
    return artifacts


def _watch_backup_progress(status, remaining, total):
    """Allow Stop between bounded SQLite backup page batches.

    :param status: SQLite status code supplied by the backup API.
    :param remaining: pages remaining in the source snapshot.
    :param total: source page count reported by SQLite.
    :returns: None; cancellation interrupts backup without publishing a snapshot.
    """
    from .cancellation import checkpoint

    checkpoint()


def _watch_snapshot_database(field_dir):
    """Capture committed rows, including WAL contents, into a closed private DB.

    :param field_dir: completed field staging directory.
    :returns: None; publishes a new snapshot only after backup and close succeed.
    :raises OSError: when the owned destination cannot be created or published.
    :raises sqlite3.Error: when the source cannot be backed up consistently.
    """
    import sqlite3
    from pathlib import Path

    source = Path(field_dir) / 'measurements' / 'measurements.db'
    if not source.exists():
        catalog = source.parent / 'spacr.duckdb'
        if catalog.is_file():
            import shutil

            folder = Path(field_dir) / '.watch_collection'
            folder.mkdir()
            partial = folder / 'measurements.partial'
            partial.mkdir()
            for name in ('spacr.duckdb', 'STORE_VERSION', 'tables', 'rows'):
                item = source.parent / name
                if item.is_dir():
                    shutil.copytree(item, partial / name)
                elif item.is_file():
                    shutil.copy2(item, partial / name)
            os.replace(partial, folder / 'measurements')
        return
    if _watch_file_identity(source) is None:
        raise ValueError('Collection producer database is not a regular file.')
    folder = Path(field_dir) / '.watch_collection'
    folder.mkdir()
    partial = folder / 'measurements.db.partial'
    incoming = sqlite3.connect(source.resolve().as_uri() + '?mode=ro', uri=True, timeout=1)
    try:
        outgoing = sqlite3.connect(partial, timeout=30.0)
        try:
            incoming.backup(outgoing, pages=256, progress=_watch_backup_progress, sleep=0.05)
            outgoing.execute('PRAGMA journal_mode=DELETE').fetchone()
        finally:
            outgoing.close()
    finally:
        incoming.close()
    os.replace(partial, folder / 'measurements.db')


def _watch_validate_collection(field_dir, work, saved, *, verify_staged,
                               volume_plan=None, snapshots=None, derived=None,
                               native_series_plan=None, vendor=None):
    """Refuse altered checkpoints or conflicting combined files before writes.

    :param field_dir: completed field staging directory.
    :param work: shared watch output directory.
    :param saved: checkpoint artifact path/hash mapping.
    :param verify_staged: True on restart; False just after fingerprinting outputs.
    :param volume_plan: fixed native Z source-to-volume plan, when enabled.
    :param snapshots: original mapped plane hashes bound before analysis.
    :param derived: derived volume hashes bound before analysis.
    :param native_series_plan: exact native T-by-Z source/output inventory.
    :param vendor: private vendor stack copy hashes, when used.
    :returns: None when collection can safely continue.
    :raises ValueError: for missing/changed outputs or conflicting combined files.
    """
    if verify_staged and _watch_collection_artifacts(
            field_dir, volume_plan=volume_plan, snapshots=snapshots,
            derived=derived, native_series_plan=native_series_plan,
            vendor=vendor) != saved:
        raise ValueError('Collection checkpoint artifacts changed; preserved outputs '
                         'must be recovered before resuming this workspace.')
    tracks_target = os.path.join(work, 'tracks')
    if (any(os.path.dirname(relative) == 'tracks' for relative in saved)
            and os.path.lexists(tracks_target)
            and (os.path.islink(tracks_target) or not os.path.isdir(tracks_target))):
        raise ValueError('Collection tracks destination is not a regular directory.')
    for relative, digest in saved.items():
        if os.path.dirname(relative) not in ('merged', 'tracks'):
            continue
        destination = os.path.join(work, relative)
        if os.path.lexists(destination) and _watch_artifact_sha256(destination) != digest:
            raise ValueError(f'Collection conflicts with an existing combined artifact: {destination}')


def _watch_status_line(ledger, waiting):
    """The progress line the GUI reads, counting the record's fields.

    :param ledger: the watch record.
    :param waiting: fields seen but not analysed yet.
    :returns: one line of text.
    """
    states = [entry.get('status') for entry in ledger['fields'].values()]
    return (f"watch_folder: {states.count('done')} analysed, {waiting} "
            f"waiting, {states.count('failed')} failed")


def _watch_check_settings(settings):
    """Resolve and check what a watch run needs before it starts.

    :param settings: the watch run settings.
    :returns: ``(src, pipeline, settle seconds, poll seconds, idle seconds)``.
    :raises ValueError: for a list of folders, a missing folder, an unknown
        ``watch_pipeline``, a bad number or an unsupported T/Z recipe.
        Timelapse and native volumes later need a complete fixed Convert map,
        or self-describing TIFF/OME-TIFF stacks of one field each.
    """
    from .utils import normalize_src_path

    src = normalize_src_path(settings.get('src'))
    if isinstance(src, list):
        if len(src) != 1:
            raise ValueError('watch_folder watches one folder; src names '
                             f'{len(src)}.')
        src = src[0]
    src = os.path.abspath(os.path.expanduser(str(src)))
    if not os.path.isdir(src):
        raise ValueError(f'watch_folder: the folder {src} does not exist.')
    native_series = _watch_truthy(settings.get('t_stack', False))
    if native_series and (not _watch_truthy(settings.get('z_stack', False))
                          or _watch_truthy(settings.get('timelapse', False))):
        raise ValueError('watch_folder t_stack native T volumes require z_stack=True and '
                         'timelapse=False; projected tracking is a separate mode.')
    if _watch_truthy(settings.get('z_stack', False)):
        if (_watch_truthy(settings.get('timelapse', False))
                or settings.get('z_segmentation_mode') != 'volumetric'
                or (not native_series and settings.get('z_axis', 0) not in (None, 0))):
            raise ValueError('watch_folder z_stack requires a T1 volumetric '
                             'recipe with z_axis=0.')
    pipeline = str(settings.get('watch_pipeline') or 'mask')
    if pipeline not in _WATCH_PIPELINES:
        raise ValueError(f'watch_pipeline must be one of {_WATCH_PIPELINES}, '
                         f'not {pipeline!r}.')
    settle = _watch_number(settings, 'watch_settle_seconds', 10.0)
    poll = _watch_number(settings, 'watch_poll_seconds', 5.0, minimum=0.01)
    idle = _watch_number(settings, 'watch_idle_minutes', 0.0) * 60.0
    if _watch_truthy(settings.get('microscope_feedback', False)):
        if pipeline not in ('mask_measure', 'mask_measure_classify'):
            raise ValueError("microscope_feedback picks events from the "
                             "measurements; set watch_pipeline to "
                             "'mask_measure'.")
        for key, default in (('microscope_max_events', 10.0),
                             ('microscope_timepoints', 1.0),
                             ('microscope_interval_seconds', 0.0)):
            _watch_number(settings, key, default)
    return src, pipeline, settle, poll, idle


def _watch_windows_change_ns(*, path=None, descriptor=None):
    """NTFS ``ChangeTime`` of ``path`` or an open ``descriptor``, or None.

    On Windows ``st_ctime`` is the creation time, so a same-size rewrite whose
    writer restores the modification time would leave the stat identity
    unchanged. NTFS still advances ``ChangeTime`` for every data or metadata
    change, which is the change time POSIX reports as ``st_ctime``.

    :param path: file to open for attribute reading only, links not followed.
    :param descriptor: an already open file descriptor.
    :returns: ``ChangeTime`` in 100 ns units, or None when it cannot be read.
    """
    import ctypes
    from ctypes import wintypes

    class _BasicInfo(ctypes.Structure):
        """``FILE_BASIC_INFO``: the four NTFS times and the attribute bits."""

        _fields_ = [('creation', ctypes.c_int64), ('access', ctypes.c_int64),
                    ('write', ctypes.c_int64), ('change', ctypes.c_int64),
                    ('attributes', wintypes.DWORD)]

    kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel32.GetFileInformationByHandleEx.argtypes = [
        wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel32.GetFileInformationByHandleEx.restype = wintypes.BOOL
    owned = None
    if descriptor is not None:
        import msvcrt

        try:
            handle = msvcrt.get_osfhandle(descriptor)
        except OSError:
            return None
    else:
        kernel32.CreateFileW.argtypes = [
            wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
            wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
        kernel32.CreateFileW.restype = wintypes.HANDLE
        owned = kernel32.CreateFileW(os.fspath(path), 0x80, 0x7, None, 3,
                                     0x02000000 | 0x00200000, None)
        if owned is None or owned == ctypes.c_void_p(-1).value:
            return None
        handle = owned
    try:
        info = _BasicInfo()
        if not kernel32.GetFileInformationByHandleEx(
                handle, 0, ctypes.byref(info), ctypes.sizeof(info)):
            return None
        return int(info.change)
    finally:
        if owned is not None:
            kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
            kernel32.CloseHandle(owned)


def _watch_stat_identity(info, *, path=None, descriptor=None):
    """Device, inode, size, mtime_ns and change time of one stat result.

    :param info: ``os.stat`` or ``os.fstat`` result for the file.
    :param path: the path ``info`` came from, when it came from a path.
    :param descriptor: the descriptor ``info`` came from, when it did.
    :returns: the identity as a JSON-safe list.
    """
    change = info.st_ctime_ns
    if os.name == 'nt':
        native = _watch_windows_change_ns(path=path, descriptor=descriptor)
        if native is not None:
            change = native
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, change]

def _watch_file_identity(path):
    """Return regular-file identity or None for missing, linked or unsafe input.

    :param path: acquired image path; the final path component is not followed.
    :returns: device, inode, size, mtime_ns and ctime_ns as a JSON-safe list.
    """
    import stat

    try:
        info = os.stat(path, follow_symlinks=False)
    except OSError:
        return None
    if not stat.S_ISREG(info.st_mode):
        return None
    return _watch_stat_identity(info, path=path)


def _watch_copy_snapshot(source, target, expected):
    """Copy one unchanged acquired file in cancellable 1 MiB chunks.

    :param source: original acquired file, opened read-only without link following.
    :param target: new path inside this field's private staging directory.
    :param expected: identity recorded when the image was last observed.
    :returns: SHA256 of copied bytes, or None when source identity changed.
    :raises OSError: for destination write errors; pipeline failures remain failures.
    :raises spacr.cancellation.PipelineCancelled: when Stop interrupts copying.
    """
    import hashlib
    import stat

    from .cancellation import checkpoint

    if expected is None or _watch_file_identity(source) != expected:
        return None
    flags = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0)
    try:
        descriptor = os.open(source, flags)
    except OSError:
        return None
    with os.fdopen(descriptor, 'rb') as incoming:
        before = os.fstat(incoming.fileno())
        identity = _watch_stat_identity(before, descriptor=incoming.fileno())
        if not stat.S_ISREG(before.st_mode) or identity != expected:
            return None
        digest = hashlib.sha256()
        copied = 0
        with open(target, 'xb') as outgoing:
            while True:
                checkpoint()
                try:
                    chunk = os.read(incoming.fileno(), min(1024 * 1024, expected[2] - copied + 1))
                except OSError:
                    return None
                if not chunk:
                    break
                copied += len(chunk)
                if copied > expected[2]:
                    return None
                outgoing.write(chunk)
                digest.update(chunk)
        after = os.fstat(incoming.fileno())
        identity = _watch_stat_identity(after, descriptor=incoming.fileno())
        if identity != expected or _watch_file_identity(source) != expected:
            return None
    if os.path.getsize(target) != expected[2]:
        return None
    os.utime(target, ns=(before.st_atime_ns, before.st_mtime_ns))
    return digest.hexdigest()


def _watch_linked_snapshot(shared, target, expected):
    """Hard-link an earlier position's private copy of the same container.

    Every position of a multi-position ND2, CZI or LIF reads the same file, so
    its first verified private copy is linked into later positions' staging
    instead of being copied again. The link joins two private copies; it
    never points at the acquired file.

    :param shared: ``(identity, private copy, SHA256)`` recorded when the
        container was first copied, or None.
    :param target: new path inside this field's private staging directory.
    :param expected: identity recorded when the acquired file was last observed.
    :returns: the copy's SHA256, or None when it must be copied afresh.
    """
    if shared is None or shared[0] != expected:
        return None
    _identity, source, digest = shared
    try:
        if os.path.getsize(source) != expected[2]:
            return None
        os.link(source, target)
    except OSError:
        return None
    return digest


def _watch_defer_snapshot(key, members, field_dir, context):
    """Discard only unanalysed staging and wait for acquired files to settle again.

    :param key: scientific field identity.
    :param members: acquired filename/channel pairs of the attempted snapshot.
    :param field_dir: private directory created for this attempt.
    :param context: mutable watcher observations and ledger.
    :returns: None; analysis retries after a fresh observation and settle interval.
    """
    import shutil

    shutil.rmtree(field_dir)
    now = time.time()
    for name, _channel in members:
        if name in context['seen']:
            context['seen'][name].update(signature=None, identity=None,
                                         changed=now, readable=False)
    context.get('analysis_entries', context['ledger']['fields'])[key].update(
        status='waiting', finished=now,
        error='Source files changed while preparing the field snapshot; waiting again.')
    _watch_save_ledger(context['ledger_path'], context['ledger'])
    print(f'watch_folder: {key} changed during snapshot copying; staging was '
          f'discarded and the field will wait for stable files again.')


def _watch_run_field(key, members, signature, context):
    """Analyse one ready field and record the outcome.

    :param key: the field key.
    :param members: ``(file name, channel)`` pairs of the field.
    :param signature: ``{file name: [size, mtime_ns]}`` of those files.
    :param context: the watch state: ``src``, ``work``, ``ledger``,
        ``ledger_path``, ``seen``, ``tried``, ``analyse`` and ``settings``.
    :raises spacr.cancellation.PipelineCancelled: when Stop was pressed
        during the field; it is recorded as interrupted first.
    """
    import shutil

    from ._gpu_governor import _GpuBatchError
    from .cancellation import PipelineCancelled

    _watch_check_map(context)
    seen, ledger = context['seen'], context['ledger']
    field_settings = context['settings']
    arrived = max(seen[name]['changed'] for name, _channel in members)
    entry = context.get('analysis_entries', ledger['fields']).setdefault(key, {})
    saved_collection = entry.get('collection_checkpoint')
    if saved_collection is None:
        entry.pop('snapshot_sha256', None)
        entry.pop('source_identity', None)
        entry.pop('derived_sha256', None)
        entry.pop('vendor_sha256', None)
        entry.pop('vendor_plan', None)
        entry.pop('voxel_size', None)
        entry.update(status='running', files=signature,
                     first_seen=min(seen[name]['first'] for name, _c in members),
                     stable_since=arrived, started=time.time(), error=None)
    else:
        arrived = entry['stable_since']
        entry.update(status='running', error=None)
    _watch_save_ledger(context['ledger_path'], ledger)
    field_dir = os.path.join(context['work'], 'fields', key)
    volume_plan = context.get('volume_plan')
    native_series_plan = context.get('native_series_plan')
    vendor = context.get('vendor')
    if vendor is not None and saved_collection is not None and entry.get('vendor_plan'):
        if vendor == 'volume':
            volume_plan[key] = entry['vendor_plan']
        elif vendor == 'series':
            native_series_plan[key] = entry['vendor_plan']
    series_field = (native_series_plan.get(key)
                    if native_series_plan is not None else None)
    try:
        identities = {name: seen[name].get('identity') for name, _channel in members}
        if saved_collection is not None:
            if entry.get('files') != signature or entry.get('source_identity') != identities:
                raise ValueError('Collection checkpoint inputs changed; preserved outputs '
                                 'cannot be combined with a new analysis attempt.')
            print(f'watch_folder: resuming collection for {key} without reanalysing it.')
        else:
            if os.path.exists(field_dir):
                shutil.rmtree(field_dir)
            os.makedirs(field_dir)
            snapshot_dir = field_dir
            if vendor is not None:
                snapshot_dir = os.path.join(field_dir, '.watch_vendor')
                os.mkdir(snapshot_dir)
            elif volume_plan is not None:
                snapshot_dir = os.path.join(field_dir, '.watch_planar')
                os.mkdir(snapshot_dir)
            print(f'watch_folder: analysing {key} ({len(members)} file(s)).')
            snapshots = {}
            shared = context.setdefault('vendor_copies', {})
            for name, _channel in members:
                target = os.path.join(snapshot_dir, os.path.basename(name))
                digest = _watch_linked_snapshot(shared.get(name), target, identities[name])
                if digest is None:
                    digest = _watch_copy_snapshot(
                        os.path.join(context['src'], name), target, identities[name])
                    if (digest is not None and vendor is not None
                            and name.lower().endswith(_WATCH_CONTAINER_SUFFIXES)):
                        shared[name] = (identities[name], target, digest)
                if digest is None:
                    _watch_defer_snapshot(key, members, field_dir, context)
                    return
                snapshots[name] = digest
            if any(_watch_file_identity(os.path.join(context['src'], name)) != identities[name]
                   for name, _channel in members):
                _watch_defer_snapshot(key, members, field_dir, context)
                return
            _watch_check_map(context)
            if vendor is not None:
                entry['vendor_sha256'] = {os.path.basename(name): digest
                                          for name, digest in snapshots.items()}
                description = (context.get('vendor_fields') or {}).get(key)
                if description is not None:
                    snapshots, vendor_plan = _watch_described_stage(
                        field_dir, snapshot_dir, description, vendor, context['settings'])
                    declared = description.get('voxel_um')
                    label = f"{description['kind'].upper()} metadata"
                else:
                    (name, _channel), = members
                    copy = os.path.join(snapshot_dir, os.path.basename(name))
                    snapshots, vendor_plan = _watch_vendor_stage(
                        field_dir, copy, key, vendor, context['settings'])
                    declared = _watch_tiff_voxel(copy) if vendor != 'timelapse' else None
                    label = 'OME-TIFF metadata'
                if vendor != 'timelapse':
                    field_settings, voxel = _watch_field_voxel(
                        context['settings'], declared, label)
                    entry['voxel_size'] = voxel
                    print(f"watch_folder: {key} voxel size z {voxel['z_um']} um "
                          f"({voxel['source']['z']}), xy {voxel['xy_um']} um "
                          f"({voxel['source']['xy']}).")
                    _watch_check_field_voxel(field_settings)
                entry['vendor_plan'] = vendor_plan
                if vendor == 'volume':
                    volume_plan[key] = vendor_plan
                elif vendor == 'series':
                    series_field = native_series_plan[key] = vendor_plan
            elif series_field is not None:
                from .convert import MAP_FILENAME

                with open(os.path.join(field_dir, MAP_FILENAME), 'xb') as handle:
                    handle.write(series_field['map_bytes'])
                    handle.flush()
                    os.fsync(handle.fileno())
                _watch_check_map(context)
            derived = (_watch_stage_volumes(field_dir, volume_plan[key])
                       if volume_plan is not None else None)
            entry.update(snapshot_sha256=snapshots, source_identity=identities)
            if derived is not None:
                entry['derived_sha256'] = derived
            _watch_save_ledger(context['ledger_path'], ledger)
            context['analyse'](field_dir, field_settings)
            _watch_snapshot_database(field_dir)
            entry['collection_checkpoint'] = {
                'artifacts': _watch_collection_artifacts(
                    field_dir, volume_plan=volume_plan[key] if volume_plan else None,
                    snapshots=snapshots, derived=derived,
                    native_series_plan=series_field,
                    vendor=entry.get('vendor_sha256')),
                'analysis_seconds': time.time() - entry['started']}
            _watch_save_ledger(context['ledger_path'], ledger)
        collection_started = time.time()
        _watch_validate_collection(
            field_dir, context['work'], entry['collection_checkpoint']['artifacts'],
            verify_staged=saved_collection is not None,
            volume_plan=volume_plan[key] if volume_plan else None,
            snapshots=entry.get('snapshot_sha256'),
            derived=entry.get('derived_sha256'),
            native_series_plan=series_field,
            vendor=entry.get('vendor_sha256'))
        _watch_check_map(context)
        database_relative = '.watch_collection/measurements.db'
        checkpointed = entry['collection_checkpoint']['artifacts']
        database_snapshot = (os.path.join(field_dir, database_relative)
                             if database_relative in checkpointed else None)
        if database_snapshot is None and any(
                name.startswith('.watch_collection/measurements/')
                for name in checkpointed):
            database_snapshot = os.path.join(field_dir, '.watch_collection',
                                             'measurements')
        _watch_collect(field_dir, context['work'], key, database_snapshot=database_snapshot)
    except (PipelineCancelled, _GpuBatchError):
        entry.update(status='interrupted', finished=time.time())
        _watch_save_ledger(context['ledger_path'], ledger)
        raise
    except Exception as exc:
        entry.update(status='failed', finished=time.time(),
                     error=f'{type(exc).__name__}: {exc}')
        context['tried'].add((key, repr(sorted(signature.items()))))
        _watch_save_ledger(context['ledger_path'], ledger)
        print(f'watch_folder: ERROR {key} failed: {type(exc).__name__}: {exc}')
        return
    finished = time.time()
    entry.update(status='done', finished=finished,
                 seconds=round(entry['collection_checkpoint']['analysis_seconds']
                               + finished - collection_started, 3),
                 waited=round(entry['started'] - arrived, 3))
    _watch_save_ledger(context['ledger_path'], ledger)
    print(f'watch_folder: analysed {key} in {entry["seconds"]:.1f} s, taken '
          f'{entry["waited"]:.1f} s after its last file stopped changing.')
    if context.get('microscope') is not None:
        _microscope_feedback(key, field_dir, context)


def _watch_ready_fields(context, now):
    """Sort the files seen so far into fields and pick the ready ones.

    :param context: the watch state of :func:`_watch_folder_and_analyse`.
    :param now: the current time.
    :returns: ``(ready, waiting)``: the ready fields as
        ``(first seen, key, members, signature)`` tuples, and how many fields
        are seen but not analysed.

    Convert binds exact basenames, including every declared Z plane; relative
    folders are provenance only. Split companions and duplicate locations are
    still rejected. Raw numeric conventions also wait for every channel ID
    through the highest selected position.
    """
    seen, fields = context['seen'], context['ledger']['fields']
    groups = {}
    if context.get('vendor') is not None:
        groups = _watch_vendor_groups(context, now)
    else:
        for name in seen:
            key, channel = _watch_observed_field_of(
                name, context['settings'], context['patterns'], context.get('series'))
            groups.setdefault(key, []).append((name, channel))
    described = context.get('vendor_fields') or {}
    manifest = context.get('manifest')
    if manifest is not None:
        for key in manifest:
            groups.setdefault(key, [])
    ready = []
    waiting = sum(entry.get('status') == 'waiting' and key not in groups
                  for key, entry in fields.items())
    for key, members in sorted(groups.items()):
        if manifest is not None and (key not in manifest or
                {os.path.basename(name) for name, _channel in members} != manifest[key]):
            waiting += 1
            warning = ('manifest', key, tuple(sorted(name for name, _c in members)))
            if warning not in context['warned']:
                context['warned'].add(warning)
                print(f'watch_folder: {key} does not yet match its exact conversion-map '
                      f'companions; missing or unexpected files remain unprocessed.')
            continue
        if manifest is None and all(channel is not None for _name, channel in members):
            origin = context['source_origin']
            if any(not str(channel).isdecimal() or int(channel) < origin
                   for _name, channel in members):
                raise ValueError(f'watch_folder: {key} has a channel ID below '
                                 'the documented origin or a nonnumeric channel; '
                                 'use the correct filename convention or a fixed '
                                 'conversion_map.csv. Existing results are preserved.')
        parents = {os.path.dirname(name) for name, _channel in members}
        channels = {str(int(channel)) if str(channel).isdecimal() else channel
                    for _name, channel in members}
        ambiguous = (len(parents) != 1 or (manifest is None and key not in described
                                            and len(channels) != len(members)))
        if ambiguous:
            waiting += 1
            warning = ('ambiguous', key, tuple(sorted(name for name, _c in members)))
            if warning not in context['warned']:
                context['warned'].add(warning)
                print(f'watch_folder: {key} has files in different acquisition '
                      f'folders or duplicate channels; waiting without combining '
                      f'them. Use unique filename field identifiers for separate '
                      f'acquisitions: {", ".join(name for name, _c in members)}')
            continue
        entry = fields.get(key, {})
        signature = {name: list(seen[name]['signature'])
                     for name, _channel in members}
        if entry.get('status') == 'done':
            previous_identity = entry.get('source_identity')
            identity_changed = isinstance(previous_identity, dict) and {
                name: seen[name].get('identity') for name, _channel in members
            } != previous_identity
            if ((signature != entry.get('files') or identity_changed)
                    and key not in context['warned']):
                context['warned'].add(key)
                print(f'watch_folder: {key} changed after it was analysed; it '
                      f'is not analysed again. Remove its entry from '
                      f'{context["ledger_path"]} to analyse it again.')
            continue
        if (key, repr(sorted(signature.items()))) in context['tried']:
            continue
        waiting += 1
        if manifest is None and None not in channels:
            if not context['source_channels'] <= channels:
                continue
        if any(now - seen[name]['changed'] < context['settle']
               for name, _channel in members):
            continue
        if key in described:
            if not _watch_described_ready(context, key, signature, now):
                continue
            ready.append((min(seen[name]['first'] for name, _c in members),
                          key, members, signature))
            continue
        unreadable = None
        for name, _channel in members:
            if seen[name]['readable']:
                continue
            unreadable = context.get('unreadable', _watch_unreadable)(
                os.path.join(context['src'], name))
            if unreadable is not None:
                seen[name]['changed'] = now
                print(f'watch_folder: {name} cannot be read yet '
                      f'({unreadable}); waiting.')
                break
            seen[name]['readable'] = True
        if unreadable is None:
            ready.append((min(seen[name]['first'] for name, _c in members),
                          key, members, signature))
    return sorted(ready), waiting


def _watch_described_ready(context, key, signature, now):
    """Whether a described vendor field is complete, decoding it once per signature.

    :param context: the watch state of :func:`_watch_folder_and_analyse`.
    :param key: the field key.
    :param signature: ``{file name: [size, mtime_ns]}`` of those members.
    :param now: the current time.
    :returns: True when every declared plane is present and reads whole. A
        field that does not read whole is decoded again only after the settle
        interval, and shared companions keep their own settle time.
    """
    from .qt.i18n import tr

    description = context['vendor_fields'][key]
    token = (key, repr(sorted(signature.items())))
    checked = context.setdefault('vendor_readable', set())
    if token in checked:
        return True
    failed = context.setdefault('vendor_failed', {})
    if failed.get(key, (None, 0.0))[0] == token and now - failed[key][1] < context['settle']:
        return False
    reason = _watch_described_unreadable(
        os.path.join(context['src'], description['folder']), description,
        context['vendor'])
    if reason is None:
        checked.add(token)
        failed.pop(key, None)
        return True
    failed[key] = (token, now)
    warning = ('described', key, reason)
    if warning not in context['warned']:
        context['warned'].add(warning)
        print(tr('watch_folder: {key} is not complete yet ({reason}); waiting.',
                 key=key, reason=reason))
    return False


def _watch_observe(context, now):
    """Record every image file's size and modification time.

    :param context: the watch state of :func:`_watch_folder_and_analyse`.
    :param now: the current time.
    :returns: True when a file appeared, changed or went away.
    """
    seen = context['seen']
    names = (_watch_images(context['src'], companions=True)
             if context.get('vendor') is not None else _watch_images(context['src']))
    changed = False
    for name in names:
        identity = _watch_file_identity(os.path.join(context['src'], name))
        if identity is None:
            if name in seen:
                del seen[name]
                changed = True
            continue
        signature = tuple(identity[2:4])
        record = seen.get(name)
        if (record is None or record['signature'] != signature
                or record.get('identity') != identity):
            seen[name] = {'signature': signature, 'identity': identity, 'changed': now,
                          'first': (record or {}).get('first', now),
                          'readable': False}
            changed = True
    for name in [name for name in seen if name not in names]:
        del seen[name]
        changed = True
    return changed


_MICROSCOPE_DRIVERS = ('simulated', 'pycromanager')
_MICROSCOPE_REIMAGED = 'reimaged'


def _microscope_matrix(settings):
    """The 2x2 matrix that turns a pixel offset into a stage offset.

    :param settings: the run settings; ``microscope_stage_transform`` holds
        ``[a, b, c, d]``, a list or its text, so that a pixel offset of
        ``dx`` columns and ``dy`` rows moves the stage by
        ``(a*dx + b*dy, c*dx + d*dy)`` micrometres.
    :returns: a float array of shape (2, 2).
    :raises ValueError: when the value is not four numbers or the matrix
        cannot be inverted.
    """
    import ast

    value = settings.get('microscope_stage_transform', [1.0, 0.0, 0.0, 1.0])
    if isinstance(value, str):
        try:
            value = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            value = None
    try:
        matrix = np.asarray(value, dtype=float).reshape(2, 2)
    except (TypeError, ValueError):
        raise ValueError('microscope_stage_transform must be four numbers '
                         f'[a, b, c, d], not {value!r}.') from None
    if not np.all(np.isfinite(matrix)) or abs(np.linalg.det(matrix)) < 1e-12:
        raise ValueError('microscope_stage_transform must be an invertible '
                         f'matrix, not {value!r}.')
    return matrix


def _microscope_stage_position(pixel, shape, centre, matrix):
    """Where the stage must go to centre the camera on one pixel of a field.

    :param pixel: ``(row, column)`` of the point in the field image.
    :param shape: ``(height, width)`` of the field image.
    :param centre: ``(x, y)`` stage position, in micrometres, at which the
        field was acquired, which is where the image centre lies.
    :param matrix: the matrix of :func:`_microscope_matrix`.
    :returns: ``(x, y)`` stage position in micrometres.
    """
    offset = np.array([float(pixel[1]) - (shape[1] - 1) / 2.0,
                       float(pixel[0]) - (shape[0] - 1) / 2.0])
    stage = np.asarray(centre[:2], dtype=float) + matrix @ offset
    return float(stage[0]), float(stage[1])


def _microscope_positions(settings):
    """The stage position each field was acquired at.

    :param settings: the run settings; ``microscope_positions`` names a table
        with the columns ``field`` (the field key the watch uses), ``x`` and
        ``y`` in micrometres, and optionally ``z``.
    :returns: ``{field key: (x, y) or (x, y, z)}``.
    Missing ``z`` values leave a field in two dimensions. Repeated field
    keys are accepted only when their stage coordinates agree exactly.

    :raises ValueError: when the file is not set, lacks a column, contains
        an invalid or non-finite coordinate, or gives conflicting positions
        for the same field.
    """
    from .tabular import read_table
    from .qt.i18n import tr

    path = str(settings.get('microscope_positions') or '').strip()
    if not path:
        raise ValueError('microscope_feedback needs microscope_positions: a '
                         'table of the stage x and y (and optionally z) of '
                         'every field.')
    frame = read_table(path, canonicalise=False)
    missing = [column for column in ('field', 'x', 'y')
               if column not in frame.columns]
    if missing:
        raise ValueError(f'microscope_positions {path} lacks the column(s) '
                         f'{", ".join(missing)}.')
    has_z = 'z' in frame.columns
    positions = {}
    for row in frame.itertuples(index=False):
        field = str(row.field)
        axes = ['x', 'y']
        if has_z and pd.notna(row.z):
            axes.append('z')
        values = []
        for axis in axes:
            try:
                value = float(getattr(row, axis))
                if not np.isfinite(value):
                    raise ValueError
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(tr(
                    'microscope_positions {path}: field {field} has a '
                    'non-finite or invalid {axis} coordinate.',
                    path=path, field=field, axis=axis)) from exc
            values.append(value)
        position = tuple(values)
        if field in positions and positions[field] != position:
            raise ValueError(tr(
                'microscope_positions {path} gives conflicting stage '
                'positions for field {field}.', path=path, field=field))
        positions[field] = position
    return positions


class _SimulatedMicroscope:
    """A stand-in microscope that acquires from a folder of field images.

    It answers the calls the feedback loop makes on a pycro-manager ``Core``
    (``get_xy_stage_device``, ``set_xy_position``, ``get_x_position``,
    ``get_y_position``, ``get_focus_device``, ``set_position``,
    ``get_position``, ``wait_for_device``, ``snap_image``, ``get_image``,
    ``get_image_width`` and ``get_image_height``), so the loop runs
    unchanged against it. Each field image is laid on the stage centred on
    its entry in the positions table and oriented by the stage transform. A
    snap returns an image of the field's size centred on the current stage
    position, cut from the nearest field and padded with zeros where it runs
    off that field. Every call is appended to ``log``.
    """

    def __init__(self, folder, positions, matrix, settings):
        """Lay the fields of ``folder`` out on the stage.

        :param folder: the folder of field images.
        :param positions: the table of :func:`_microscope_positions`.
        :param matrix: the matrix of :func:`_microscope_matrix`.
        :param settings: the run settings, for the filename pattern; the
            file with the lowest channel of each field is used. The folder
            is read at every snap, so fields may still be arriving.
        """
        self.log, self._matrix = [], matrix
        self._folder, self._positions = folder, positions
        self._settings, self._patterns = settings, {}
        self._x = self._y = self._z = 0.0
        self._image = self._width = self._height = None
        self._cache = {}

    def _layout(self):
        """Place every field image now in the folder at its stage position.

        :returns: ``(centre, path)`` pairs, one per field.
        :raises ValueError: when no image belongs to a listed field.
        """
        chosen = {}
        for name in _watch_images(self._folder):
            key, channel = _watch_field_of(name, self._settings,
                                           self._patterns)
            if key in self._positions:
                rank = (channel is not None, str(channel), name)
                if key not in chosen or rank < chosen[key][0]:
                    chosen[key] = (rank, os.path.join(self._folder, name))
        if not chosen:
            raise ValueError(f'The simulated microscope found no image in '
                             f'{self._folder} whose field is in '
                             f'microscope_positions.')
        return [(self._positions[key][:2], path)
                for key, (_rank, path) in sorted(chosen.items())]

    def _field(self, path):
        """Read one field image once, as a 2-D array."""
        if path not in self._cache:
            import tifffile
            from skimage.io import imread

            image = (tifffile.imread(path)
                     if path.lower().endswith(('.tif', '.tiff'))
                     else imread(path))
            image = np.asarray(image)
            while image.ndim > 2:
                image = image[0]
            self._cache[path] = image
        return self._cache[path]

    def get_xy_stage_device(self):
        """The stage device name."""
        return 'SimulatedXYStage'

    def get_focus_device(self):
        """The focus device name."""
        return 'SimulatedZStage'

    def set_xy_position(self, x, y):
        """Move the stage to ``(x, y)`` micrometres."""
        self._x, self._y = float(x), float(y)
        self.log.append(('set_xy_position', self._x, self._y))

    def get_x_position(self):
        """The stage x in micrometres."""
        return self._x

    def get_y_position(self):
        """The stage y in micrometres."""
        return self._y

    def set_position(self, z):
        """Move the focus to ``z`` micrometres."""
        self._z = float(z)
        self.log.append(('set_position', self._z))

    def get_position(self):
        """The focus position in micrometres."""
        return self._z

    def wait_for_device(self, name):
        """Return at once: the simulated stage arrives instantly."""
        self.log.append(('wait_for_device', name))

    def snap_image(self):
        """Acquire the view centred on the current stage position."""
        here = np.array([self._x, self._y])
        centre, path = min(self._layout(), key=lambda field: float(
            np.hypot(*(np.asarray(field[0]) - here))))
        field = self._field(path)
        height, width = field.shape
        column, row = np.linalg.solve(self._matrix,
                                      here - np.asarray(centre, float))
        row, column = int(round(row)), int(round(column))
        view = np.zeros_like(field)
        top, left = max(row, 0), max(column, 0)
        bottom, right = min(row + height, height), min(column + width, width)
        if top < bottom and left < right:
            view[top - row:bottom - row, left - column:right - column] = \
                field[top:bottom, left:right]
        self._image, self._height, self._width = view, height, width
        self.log.append(('snap_image', self._x, self._y))

    def get_image(self):
        """The last snapped image, flattened as Micro-Manager returns it."""
        if self._image is None:
            raise RuntimeError('snap_image was not called.')
        return self._image.ravel()

    def get_image_width(self):
        """The width of the last snapped image."""
        return self._width

    def get_image_height(self):
        """The height of the last snapped image."""
        return self._height


def _microscope_open(settings, src):
    """Connect to the microscope named by ``microscope_driver``.

    ``'simulated'`` builds a :class:`_SimulatedMicroscope` on
    ``microscope_simulated_folder`` (blank means ``src``); ``'pycromanager'``
    connects to a running Micro-Manager through pycro-manager's ``Core``.

    :param settings: the run settings.
    :param src: the watched folder.
    :returns: an object with the pycro-manager ``Core`` calls the feedback
        loop uses.
    :raises ValueError: for an unknown driver.
    :raises ImportError: when pycro-manager is not installed.
    """
    driver = str(settings.get('microscope_driver') or 'simulated')
    if driver not in _MICROSCOPE_DRIVERS:
        raise ValueError(f'microscope_driver must be one of '
                         f'{_MICROSCOPE_DRIVERS}, not {driver!r}.')
    if driver == 'pycromanager':
        try:
            from pycromanager import Core
        except ImportError as exc:
            raise ImportError(
                "microscope_driver 'pycromanager' needs the pycromanager "
                "package: pip install pycromanager. Start Micro-Manager and "
                "tick Tools > Options > Run server on port 4827 before the "
                "run.") from exc
        return Core()
    folder = str(settings.get('microscope_simulated_folder') or '').strip()
    return _SimulatedMicroscope(folder or src, _microscope_positions(settings),
                                _microscope_matrix(settings), settings)


def _microscope_events(field_dir, settings):
    """The objects of one analysed field that should be imaged again.

    The ``microscope_event_table`` table of the field's measurements is
    filtered by ``microscope_event_query`` (a pandas query; blank keeps
    every object), and at most ``microscope_max_events`` rows are kept in
    table order. Each event is placed at the object's intensity-weighted
    centroid in the lowest measured channel.

    :param field_dir: the analysed field folder.
    :param settings: the run settings.
    :returns: ``(events, shape)``: a list of dicts with ``object`` and
        ``pixel`` ``[row, column]``, and the field's ``(height, width)``.
    :raises ValueError: when the field has no measurements, the table lacks
        centroids or the query fails.
    """
    import re

    from . import measurement_store
    from .image_store import _field_header, _is_merged_store, _list_fields
    from .tabular import database_tables, read_table

    db = os.path.join(field_dir, 'measurements', 'measurements.db')
    if not (os.path.exists(db) or measurement_store.store_native(db)):
        raise ValueError('microscope_feedback needs measurements: set '
                         "watch_pipeline to 'mask_measure'.")
    table = str(settings.get('microscope_event_table') or 'cell')
    merged = os.path.join(field_dir, 'fov.ome.zarr')
    if not _is_merged_store(merged):
        merged = _layout_merged_dir(field_dir)
    stacks = sorted(_list_fields(merged)) if os.path.isdir(merged) else []
    if not stacks:
        raise ValueError('The field has no merged stack to size events by.')
    shape = tuple(_field_header(os.path.join(merged, stacks[0]))[0][:2])
    if table not in database_tables(db):
        return [], shape
    frame = read_table(db, table=table)
    query = str(settings.get('microscope_event_query') or '').strip()
    if query and not frame.empty:
        try:
            frame = frame.query(query)
        except Exception as exc:
            raise ValueError(f'microscope_event_query {query!r} failed on '
                             f'the {table} table: {exc}') from None
    limit = int(_watch_number(settings, 'microscope_max_events', 10.0))
    frame = frame.head(limit)
    found = sorted((int(match.group(1)), column) for column in frame.columns
                   for match in [re.search(r'channel_(\d+)_centroid_weighted-0$',
                                           column)] if match)
    if found:
        row_column = found[0][1]
    elif 'centroid-0' in frame.columns:
        row_column = 'centroid-0'
    else:
        raise ValueError(f'The {table} table has no centroid columns.')
    column_column = row_column[:-1] + '1'
    label = next((name for name in ('object_label', 'label', f'{table}_label')
                  if name in frame.columns), None)
    names = frame[label].tolist() if label else frame.index.tolist()
    events = []
    for name, row, column in zip(names, frame[row_column].tolist(),
                                 frame[column_column].tolist()):
        if pd.isna(row) or pd.isna(column):
            continue
        events.append({'object': str(name),
                       'pixel': [float(row), float(column)]})
    return events, shape


def _microscope_queue(key, field_dir, context):
    """Turn a field's events into stage positions and queue them.

    :param key: the field key.
    :param field_dir: the analysed field folder.
    :param context: the watch state; its ledger entry for ``key`` gains an
        ``events`` list whose items carry ``object``, ``pixel``, ``stage``
        and ``status`` (``'queued'``, or ``'no_position'`` when the field is
        not in ``microscope_positions``).
    :returns: the number of events queued.
    """
    settings = context['settings']
    events, shape = _microscope_events(field_dir, settings)
    centre = context['positions'].get(key)
    for number, event in enumerate(events):
        event['id'] = f'{key}_e{number:03d}'
        if centre is None:
            event.update(stage=None, status='no_position')
            continue
        x, y = _microscope_stage_position(event['pixel'], shape, centre,
                                          context['matrix'])
        event['stage'] = [x, y] + list(centre[2:])
        event['status'] = 'queued'
    context['ledger']['fields'][key]['events'] = events
    _watch_save_ledger(context['ledger_path'], context['ledger'])
    if events and centre is None:
        print(f'watch_folder: {key} has {len(events)} event(s) but no entry '
              f'in microscope_positions; they are not imaged.')
    return sum(event['status'] == 'queued' for event in events)


def _microscope_acquire(event, context):
    """Move to one queued event and image it.

    ``microscope_timepoints`` images are taken ``microscope_interval_seconds``
    apart and written as TIFFs to ``src/spacr_watch/reimaged``.

    :param event: a queued event of :func:`_microscope_queue`.
    :param context: the watch state, with the open ``microscope``.
    :returns: the written file names.
    """
    from .tiff_io import write_tiff
    from .cancellation import checkpoint

    core, settings = context['microscope'], context['settings']
    frames = max(1, int(_watch_number(settings, 'microscope_timepoints', 1.0)))
    interval = _watch_number(settings, 'microscope_interval_seconds', 0.0)
    out = os.path.join(context['work'], _MICROSCOPE_REIMAGED)
    os.makedirs(out, exist_ok=True)
    x, y = event['stage'][:2]
    core.set_xy_position(x, y)
    core.wait_for_device(core.get_xy_stage_device())
    if len(event['stage']) > 2:
        core.set_position(event['stage'][2])
        core.wait_for_device(core.get_focus_device())
    names = []
    for frame in range(frames):
        if frame:
            deadline = time.time() + interval
            while time.time() < deadline:
                checkpoint()
                time.sleep(min(0.25, max(0.0, deadline - time.time())))
        core.snap_image()
        pixels = np.asarray(core.get_image()).reshape(
            int(core.get_image_height()), int(core.get_image_width()))
        name = f"{event['id']}_t{frame:03d}.tif"
        write_tiff(os.path.join(out, name), pixels,
                   metadata={'stage_x_um': x, 'stage_y_um': y})
        names.append(name)
    return names


def _microscope_drain(context):
    """Image every queued event in the watch record, oldest field first.

    Events whose acquisition fails are marked ``'failed'`` with the error and
    are not retried within the session.

    :param context: the watch state, with the open ``microscope``.
    :returns: how many events were imaged.
    """
    from .cancellation import PipelineCancelled

    ledger, imaged = context['ledger'], 0
    order = sorted(ledger['fields'].items(),
                   key=lambda item: item[1].get('finished') or 0)
    for key, entry in order:
        for event in entry.get('events') or ():
            if event.get('status') != 'queued':
                continue
            try:
                event['files'] = _microscope_acquire(event, context)
            except PipelineCancelled:
                raise
            except Exception as exc:
                event.update(status='failed',
                             error=f'{type(exc).__name__}: {exc}')
                print(f"watch_folder: ERROR imaging {event['id']} failed: "
                      f"{event['error']}")
            else:
                event['status'] = 'acquired'
                event['acquired'] = time.time()
                imaged += 1
                x, y = event['stage'][:2]
                print(f"watch_folder: imaged {event['id']} at stage "
                      f"({x:.1f}, {y:.1f}) um.")
            _watch_save_ledger(context['ledger_path'], ledger)
    return imaged


def _microscope_feedback(key, field_dir, context):
    """Send one analysed field's events to the microscope.

    :param key: the field key.
    :param field_dir: the analysed field folder.
    :param context: the watch state, with the open ``microscope``.
    """
    from .cancellation import PipelineCancelled

    try:
        queued = _microscope_queue(key, field_dir, context)
        if queued:
            print(f'watch_folder: {queued} event(s) of {key} queued for '
                  f're-imaging.')
        _microscope_drain(context)
    except PipelineCancelled:
        raise
    except Exception as exc:
        context['ledger']['fields'][key]['feedback_error'] = (
            f'{type(exc).__name__}: {exc}')
        _watch_save_ledger(context['ledger_path'], context['ledger'])
        print(f'watch_folder: ERROR microscope feedback for {key} failed: '
              f'{type(exc).__name__}: {exc}')


def _watch_closed_pool_spec(settings, manifest, map_sha256, mask_sha256, measure_sha256=None):
    """Bind one finite acquisition to the unchanged legacy batch pipeline.

    A closed pool waits for the entire fixed Convert map. It never estimates
    future members or releases a partial percentile pool at an idle timeout.
    Randomized order and streaming/native/time-series recipes are outside
    this static projected v1 subset; their ordinary watch paths remain intact.
    """
    import hashlib
    import json

    mode = str(settings.get('watch_normalization_pool') or 'per_field')
    if mode == 'per_field':
        return None
    if mode != 'fixed_map':
        raise ValueError('watch_normalization_pool must be per_field or fixed_map.')
    if manifest is None:
        raise ValueError('watch_folder: fixed_map normalization needs a finite '
                         'conversion_map.csv; an open-ended pool is not supported.')
    if (any(_watch_truthy(settings.get(key, False))
            for key in ('timelapse', 'z_stack', 'microscope_feedback'))
            or str(settings.get('pipeline_style') or 'v1').strip().lower() != 'v1'
            or settings.get('watch_pipeline', 'mask') not in ('mask', 'mask_measure')):
        raise ValueError('watch_folder: fixed_map normalization supports static '
                         'projected v1 Mask or Mask/Measure without feedback.')
    if settings.get('randomize') is not False:
        raise ValueError('watch_folder: fixed_map normalization requires explicit '
                         'randomize=False for deterministic legacy batch order.')
    batch_size = settings.get('batch_size', 50)
    if type(batch_size) is not int or batch_size <= 1:
        raise ValueError('watch_folder: fixed_map normalization requires an integer '
                         'batch_size greater than one.')
    from .io import _escaped_field_stem
    from .utils import _extract_filename_metadata

    merged_filenames, patterns = {}, {}
    for field, names in sorted(manifest.items()):
        stems = set()
        for name in sorted(names):
            pattern = _watch_pattern(settings, os.path.splitext(name)[1].lstrip('.'), patterns)
            if pattern is None or 'plateID' not in pattern.groupindex:
                raise ValueError('watch_folder: fixed_map normalization requires '
                                 'filenames declaring their plate identity.')
            parsed = _extract_filename_metadata(
                [name], settings['src'], pattern, settings.get('metadata_type', 'cellvoyager'))
            if sum(map(len, parsed.values())) != 1:
                raise ValueError('watch_folder: fixed_map normalization cannot '
                                 'identify every declared legacy batch stack.')
            stems.update(_escaped_field_stem(key[0], key[1], key[2], key[4])
                         for key in parsed)
        if len(stems) != 1:
            raise ValueError('watch_folder: each mapped field must identify exactly '
                             'one legacy batch stack for fixed_map normalization.')
        merged_filenames[field] = stems.pop() + '.npy'
    if len(set(merged_filenames.values())) != len(merged_filenames):
        raise ValueError('watch_folder: declared fields collide after legacy '
                         'batch filename canonicalization.')
    spec = {'mode': mode, 'field_order': sorted(manifest),
            'companions': {key: sorted(manifest[key]) for key in sorted(manifest)},
            'merged_filenames': merged_filenames,
            'stack_order': sorted(merged_filenames.values()),
            'batch_size': batch_size, 'conversion_map_sha256': map_sha256,
            'mask_settings_sha256': mask_sha256,
            'pipeline': settings.get('watch_pipeline', 'mask'),
            'measure_settings_sha256': measure_sha256}
    encoded = json.dumps(spec, sort_keys=True, separators=(',', ':')).encode('utf-8')
    return {**spec, 'id': 'closed_pool_' + hashlib.sha256(encoded).hexdigest()}


def _watch_closed_pool_inputs(src, spec):
    """Refuse inputs outside the declared cohort instead of silently pooling them."""
    expected = {name for names in spec['companions'].values() for name in names}
    observed = _watch_images(src)
    basenames = [os.path.basename(name) for name in observed]
    if len(basenames) != len(set(basenames)) or not set(basenames) <= expected:
        raise ValueError('watch_folder: fixed normalization pool has unexpected or '
                         'duplicate inputs outside its exact fixed map.')


def _watch_closed_pool_resume(context):
    """Verify complete cohort input and output provenance before resuming writes."""
    spec = context['normalization_pool']
    entry = context['ledger'].get('normalization_cohorts', {}).get(spec['id'], {})
    if entry.get('collection_checkpoint') is None:
        if (entry.get('status') == 'done'
                or any(context['ledger']['fields'].get(field, {}).get('status') == 'done'
                       for field in spec['field_order'])):
            raise ValueError('watch_folder: completed normalization cohort lacks '
                             'its collection checkpoint; provenance is unknown.')
        return
    expected = {name for names in spec['companions'].values() for name in names}
    snapshots = entry.get('snapshot_sha256', {})
    if ({os.path.basename(name) for name in snapshots} != expected
            or len(snapshots) != len(expected)):
        raise ValueError('watch_folder: normalization cohort input hashes are '
                         'incomplete; preserved results cannot be resumed.')
    observed = set(_watch_images(context['src']))
    for name, digest in snapshots.items():
        path = os.path.join(context['src'], name)
        if (name not in observed
                or _watch_file_identity(path) != entry.get('source_identity', {}).get(name)
                or _watch_artifact_sha256(path) != digest):
            raise ValueError('watch_folder: normalization cohort inputs changed; '
                             'use a separate workspace. Existing results are preserved.')
    _watch_validate_collection(
        os.path.join(context['work'], 'fields', spec['id']), context['work'],
        entry['collection_checkpoint']['artifacts'], verify_staged=True)


def _watch_closed_pool_ready(context, ready):
    """Release the complete declared cohort once; never release a partial window."""
    spec = context['normalization_pool']
    _watch_closed_pool_inputs(context['src'], spec)
    by_field = {key: (first, members, signature)
                for first, key, members, signature in ready}
    if set(by_field) != set(spec['field_order']):
        return []
    members = [member for key in spec['field_order'] for member in by_field[key][1]]
    signature = {name: value for key in spec['field_order']
                 for name, value in by_field[key][2].items()}
    if (spec['id'], repr(sorted(signature.items()))) in context['tried']:
        return []
    return [(min(value[0] for value in by_field.values()), spec['id'], members, signature)]


def _watch_run_closed_pool(key, members, signature, context):
    """Collect one whole-pool checkpoint while retaining scientific field identities."""
    spec, ledger = context['normalization_pool'], context['ledger']
    callback = context['analyse']

    def analyse_pool(directory, settings):
        """Analyse the closed cohort and verify its original inputs and outputs.

        :param directory: staged directory for this cohort's batch run.
        :param settings: the settings supplied to the cohort analysis callback.
        """
        from .cancellation import checkpoint

        checkpoint()
        callback(directory, settings)
        checkpoint()
        _watch_closed_pool_inputs(context['src'], spec)
        identities = ledger['normalization_cohorts'][key]['source_identity']
        if any(_watch_file_identity(os.path.join(context['src'], name)) != identity
               for name, identity in identities.items()):
            raise ValueError('Closed normalization cohort inputs changed during '
                             'analysis; outputs are not published.')
        expected = set(spec['merged_filenames'].values())
        merged = _layout_merged_dir(directory)
        if not os.path.isdir(merged) or set(_overlay_candidates(merged)) != expected:
            raise RuntimeError('Closed normalization cohort did not produce every '
                               'declared merged field; partial outputs are not published.')

    pooled = {**context, 'analysis_entries': ledger['normalization_cohorts'],
              'analyse': analyse_pool}
    try:
        _watch_run_field(key, members, signature, pooled)
    finally:
        unit = ledger['normalization_cohorts'][key]
        for field in spec['field_order']:
            names = {name for name, _channel in members
                     if os.path.basename(name) in spec['companions'][field]}
            entry = ledger['fields'].setdefault(field, {})
            entry.update(normalization_cohort=key,
                         status=unit.get('status', 'waiting'), error=unit.get('error'),
                         files={name: signature[name] for name in names},
                         source_identity={name: unit.get('source_identity', {}).get(name)
                                          for name in names})
            for timing in ('first_seen', 'stable_since', 'started', 'finished', 'seconds', 'waited'):
                if timing in unit:
                    entry[timing] = unit[timing]
        _watch_save_ledger(context['ledger_path'], ledger)


def _watch_folder_and_analyse(settings, analyse=None):
    """Watch an acquisition folder and analyse each field as it arrives.

    The folder ``src`` is scanned every ``watch_poll_seconds``. A file is
    ready once its size and modification time have not changed for
    ``watch_settle_seconds`` and it reads whole. With a fixed Convert map,
    every mapped channel, Z plane and timepoint must be present. Without a map,
    a timelapse, ``z_stack`` or ``t_stack`` watch takes each TIFF/OME-TIFF stack
    as one field once every plane its OME, ImageJ or shaped metadata declares
    is in the file and decodes; the stack is split privately into Convert
    planes for the same mapped route. ND2, CZI and LIF files (optional
    ``vendor-watch`` readers) give one field per position, complete once the
    file holds every frame, scene and plane its own metadata declares and
    each decodes. Per-plane series are described by a Micro-Manager
    ``metadata.txt``, an OME ``*.companion.ome`` or an Opera/Operetta
    ``Index.xml``; a field is taken once every plane the companion declares
    is present and decodes. CellVoyager per-plane files without a companion
    still stop the watch. Without a map, a known
    numeric convention must supply the documented channel origin through the
    highest selected position; an unknown origin is refused before output.
    Fields are told apart by the ``metadata_type`` or ``custom_regex`` filename
    pattern, and a file whose name carries no channel is a field by itself.
    Images already in the folder are analysed first.

    Without a map, a ``z_stack`` or ``t_stack`` watch fills its unset recipe
    keys for 3-D fields (``z_segmentation_mode='volumetric'``, ``z_axis=0``
    or ``t_axis_order='TZYX'``), and each field takes an unset
    ``voxel_size_z_um`` or ``voxel_size_xy_um`` from the pixel size and Z step
    its ND2, CZI, LIF or OME-TIFF metadata declares; a value in the settings
    always wins, and the log and the field's record name each value's source.
    Fields are analysed one at a time: the GUI routes log output, Stop,
    pause and the run journal per thread, and each field's Cellpose run
    already uses the GPU and ``n_jobs`` workers.

    Each ready field is copied into ``src/spacr_watch/fields/<field>``, so
    the pipeline never writes to the acquired files, and analysed there on
    its own by ``watch_pipeline``: ``'mask'`` runs Make
    Masks, ``'mask_measure'`` then runs Measure with the settings file named
    by ``watch_measure_settings``. Its merged stacks are linked into
    ``src/spacr_watch/merged`` and its measurements appended to
    ``src/spacr_watch/measurements/measurements.db``. The
    ``'mask_measure_classify'`` pipeline also applies a saved CV model and
    collects its per-object predictions in that database. A mapped timelapse
    also collects its flat track CSVs under ``src/spacr_watch/tracks``. Native T-by-Z
    Mask waits for all mapped planes. Default ``watch_normalization_pool='per_field'``
    preprocesses fields alone, matching batch size 1. The opt-in ``'fixed_map'``
    waits for every declared companion before running one static projected v1
    Mask or Mask/Measure cohort with its unchanged legacy batch size, sorted
    stack order, shared percentiles and padding. Randomization must be off;
    idle timeouts never release an incomplete normalization pool. One cohort
    checkpoint binds its membership, recipes and original input hashes.

    ``src/spacr_watch/watch_ledger.json`` records every field with its files,
    when it arrived, started and finished, and whether it succeeded. It is
    written after every change, so a restarted watch skips the fields already
    analysed; a field that failed is tried again on the next start, and a
    field interrupted by Stop is analysed again from its images.

    The watch runs until Stop is pressed, or until nothing has changed in the
    folder for ``watch_idle_minutes`` when that is above 0. Stop takes effect
    between fields and while waiting.

    With ``microscope_feedback`` on, the objects of each measured field that
    match ``microscope_event_query`` in ``microscope_event_table`` become
    events. Each event's centroid is turned into a stage position from the
    field's entry in ``microscope_positions`` and the
    ``microscope_stage_transform`` matrix, queued in the field's record and
    imaged by the ``microscope_driver`` microscope, ``microscope_timepoints``
    times ``microscope_interval_seconds`` apart, into
    ``src/spacr_watch/reimaged``. Events still queued when a watch ends are
    imaged when the next one starts.

    :param settings: Make Masks settings with ``src`` naming one folder, plus
        the ``watch_*`` keys.
    :param analyse: the callable run on each field folder as
        ``analyse(field_dir, settings)``; None runs the chosen pipeline.
    :returns: a dict with ``done``, ``failed`` and ``incomplete`` lists of
        field keys and the ``ledger`` path.
    :raises ValueError: see :func:`_watch_check_settings`.
    :raises spacr.cancellation.PipelineCancelled: when Stop was pressed; the
        record is saved first.

    The settings are deep-copied at the start, so a callback or UI edit cannot
    change the recipe between live fields.
    """
    from .psf_pipeline import (_validate_unmix_plate_scope,
                               _validate_unmix_matrix_scope)

    _validate_unmix_plate_scope(settings)
    _validate_unmix_matrix_scope(settings)
    from .cancellation import PipelineCancelled, checkpoint

    settings, recipe_defaults = _watch_vendor_recipe(settings)
    src, pipeline, settle, poll, idle = _watch_check_settings(settings)
    from copy import deepcopy

    settings = deepcopy(dict(settings))
    if recipe_defaults:
        print('watch_folder: vendor stacks are read as 3-D fields; using '
              + ', '.join(f'{key}={value!r}' for key, value in recipe_defaults.items())
              + ' (unset in the settings).')
    from_files = not _watch_voxel_known(settings)
    _, mask_sha256 = _watch_mask_recipe(settings)
    native_series = _watch_truthy(settings.get('t_stack', False))
    series = _watch_truthy(settings.get('timelapse', False)) or native_series
    manifest, map_sha256 = _watch_map_manifest(
        src, {**settings, 'timelapse': True} if native_series else settings)
    native_volume = _watch_truthy(settings.get('z_stack', False))
    volume_plan, native_series_plan = None, None
    vendor = None
    if manifest is None and (series or native_volume):
        vendor = ('series' if native_series else 'volume' if native_volume
                  else 'timelapse')
        if (str(settings.get('metadata_type', 'cellvoyager')).lower() != 'cellvoyager'
                or settings.get('custom_regex') not in (None, '', 'None')):
            raise ValueError('watch_folder: without conversion_map.csv, a T or Z '
                             'watch reads each self-describing TIFF/OME-TIFF stack '
                             'as one field and needs the CellVoyager convention '
                             'for its derived planes.')
        present = _watch_images(src, companions=True)
        described_dirs = {os.path.dirname(name) for name in present
                          if _watch_companion_kind(name)}
        planar = [name for name in present
                  if not _watch_companion_kind(name)
                  and os.path.dirname(name) not in described_dirs
                  and _watch_field_of(name, settings, {})[1] is not None]
        if planar:
            raise ValueError(f'watch_folder: {planar[0]} is one plane of a per-plane '
                             'series; per-plane T/Z series need a companion (metadata.txt, '
                             '*.companion.ome or Index.xml) or a fixed Convert map '
                             '(conversion_map.csv) declaring every plane before the '
                             'watch starts.')
    if native_series:
        from .psf_pipeline import processing_requested
        from .zstack import plan_4d_from_settings

        if (str(settings.get('metadata_type', 'cellvoyager')).lower()
                != 'cellvoyager' or settings.get('custom_regex') not in (None, '', 'None')):
            raise ValueError('watch_folder: native T-by-Z requires a fixed Convert '
                             'map or self-describing stacks, and CellVoyager target names.')
        if (pipeline != 'mask' or _watch_truthy(settings.get('microscope_feedback', False))
                or _watch_truthy(settings.get('apply_model_to_dataset', False))
                or _watch_truthy(settings.get('generate_training_dataset', False))
                or _watch_truthy(settings.get('real_object_classifier', False))):
            raise ValueError('watch_folder: native T-by-Z supports Mask only, without '
                             'Measure, tracking, Classify or feedback.')
        if (settings.get('test_mode') or settings.get('illumination_correction')
                or processing_requested(settings) or settings.get('plot')
                or settings.get('adjust_cells')
                or settings.get('segmentation_backend', 'cellpose') != 'cellpose'):
            raise ValueError('watch_folder: native T-by-Z requires plain Cellpose '
                             'Mask without sampling, plots, adjustment, illumination or PSF.')
        plan = plan_4d_from_settings(
            {**settings, 'anisotropy': 1.0} if vendor is not None and from_files else settings)
        if (plan is None or plan.t_axis != 0 or plan.z_axis != 1
                or plan.z_mode != 'volumetric' or plan.frame_interval_s is None):
            raise ValueError('watch_folder: native T-by-Z needs explicit TZYX axes, '
                             'frame interval and volumetric Z spacing.')
        native_series_plan = (_watch_native_series_plan(src, settings, manifest, map_sha256)
                              if manifest is not None else {})
    if native_volume and not native_series:
        if (str(settings.get('metadata_type', 'cellvoyager')).lower() != 'cellvoyager'
                or settings.get('custom_regex') not in (None, '', 'None')):
            raise ValueError('watch_folder: native Z requires the CellVoyager '
                             'filename convention used by Convert.')
        if pipeline == 'mask_measure_classify' or _watch_truthy(
                settings.get('microscope_feedback', False)):
            raise ValueError('watch_folder: native Z supports mask or '
                             'mask_measure without microscope feedback.')
        from .psf_pipeline import processing_requested
        from .zstack import plan_from_settings

        if _watch_truthy(settings.get('illumination_correction', False)) or processing_requested(settings):
            raise ValueError('watch_folder: native Z raw-volume ingest does not '
                             'support illumination or PSF preprocessing.')
        plan_from_settings({**settings, 'z_axis': 0,
                            **({'anisotropy': 1.0} if vendor is not None and from_files else {})})
        volume_plan = (_watch_volume_plan(src, settings, manifest, map_sha256)
                       if manifest is not None else {})
    if series:
        if (str(settings.get('metadata_type', 'cellvoyager')).lower() != 'cellvoyager'
                or settings.get('custom_regex') not in (None, '', 'None')):
            raise ValueError('watch_folder: mapped timelapse requires the '
                             'CellVoyager filename convention used by Convert.')
        if pipeline == 'mask_measure_classify' or _watch_truthy(
                settings.get('microscope_feedback', False)):
            raise ValueError('watch_folder: mapped timelapse supports mask or '
                             'mask_measure without microscope feedback.')
    source_channels = (_watch_source_channels(settings)
                       if manifest is None and vendor is None else None)
    measure_sha256 = None
    if pipeline in ('mask_measure', 'mask_measure_classify'):
        measure_recipe, measure_sha256 = _watch_measure_recipe(settings)
        if native_volume:
            from .measure import resolve_measurement_spacing
            from .settings import get_measure_crop_settings

            if _watch_truthy(measure_recipe.get('timelapse', False)):
                raise ValueError('watch_folder: native Z Measure recipe must be T1.')
            effective_measure = get_measure_crop_settings(deepcopy(measure_recipe))
            if any(_watch_truthy(effective_measure.get(key, False))
                   for key in ('save_png', 'save_arrays', 'plot')):
                raise ValueError('watch_folder: native Z Measure cannot save '
                                 '2-D crops, arrays or plots from 3-D fields.')
            if vendor is None or _watch_voxel_known(effective_measure):
                resolve_measurement_spacing(effective_measure, 3)
        settings = {**settings, 'watch_measure_snapshot': measure_recipe}
    classify_sha256 = None
    classify_model_sha256 = None
    if pipeline == 'mask_measure_classify':
        classify_recipe, classify_sha256, classify_model_sha256 = (
            _watch_classify_recipe(settings))
    normalization_pool = _watch_closed_pool_spec(
        settings, manifest, map_sha256, mask_sha256, measure_sha256)
    if normalization_pool is not None:
        _watch_closed_pool_inputs(src, normalization_pool)
    work = os.path.join(src, _WATCH_DIR)
    os.makedirs(work, exist_ok=True)
    ledger_path = os.path.join(work, _WATCH_LEDGER)
    ledger = _watch_load_ledger(ledger_path, src)
    if ledger['fields'] and ledger.get('normalization_pool') != normalization_pool:
        raise ValueError('watch_folder: normalization pool differs or its provenance '
                         'is unknown; use a separate watch workspace.')
    if ledger['fields'] and ledger.get('vendor_stacks') != vendor:
        raise ValueError('watch_folder: the saved record was made with a different '
                         'stack ingest; use a separate watch workspace.')
    if ledger['fields'] and ledger.get('pipeline') != pipeline:
        raise ValueError(
            'watch_folder: the saved pipeline differs or is unknown; use a '
            'separate watch workspace for a different pipeline. Existing '
            'results and the saved record are preserved.')
    if (ledger.get('conversion_map_sha256') != map_sha256 and
            (ledger['fields'] or 'conversion_map_sha256' in ledger)):
        raise ValueError('watch_folder: conversion_map.csv differs from the saved watch '
                         'record; use a separate watch workspace. Existing results are preserved.')
    if pipeline in ('mask_measure', 'mask_measure_classify'):
        if ledger['fields'] and ledger.get('measure_settings_sha256') != measure_sha256:
            raise ValueError(
                'watch_folder: Measure settings differ from the saved recipe or '
                'its provenance is unknown; use a separate watch workspace. '
                'Existing results and the saved record are preserved.')
        ledger['measure_settings_sha256'] = measure_sha256
    if pipeline == 'mask_measure_classify':
        if ledger['fields'] and ledger.get('classify_settings_sha256') != classify_sha256:
            raise ValueError(
                'watch_folder: Classify settings or model differ from the saved '
                'recipe or their provenance is unknown; use a separate watch '
                'workspace. Existing results and the saved record are preserved.')
        classify_recipe['model_path'] = _watch_classify_model_snapshot(
            work, classify_recipe['model_path'], classify_model_sha256)
        settings = {**settings, 'watch_classify_snapshot': classify_recipe}
        ledger['classify_settings_sha256'] = classify_sha256
        ledger['classify_model_sha256'] = classify_model_sha256
    if ledger['fields'] and ledger.get('mask_settings_sha256') != mask_sha256:
        raise ValueError(
            'watch_folder: Mask settings differ from the saved recipe or '
            'its provenance is unknown; use a separate watch workspace. '
            'Existing results and the saved record are preserved.')
    ledger['mask_settings_sha256'] = mask_sha256
    ledger['conversion_map_sha256'] = map_sha256
    ledger['pipeline'] = pipeline
    if vendor is not None:
        ledger['vendor_stacks'] = vendor
    if normalization_pool is not None:
        ledger['normalization_pool'] = normalization_pool
        cohorts = ledger.setdefault('normalization_cohorts', {})
        if set(cohorts) - {normalization_pool['id']}:
            raise ValueError('watch_folder: saved normalization cohort membership is unknown.')
        cohorts.setdefault(normalization_pool['id'], {'status': 'waiting'})
        for field in normalization_pool['field_order']:
            ledger['fields'].setdefault(field, {'status': 'waiting',
                                               'normalization_cohort': normalization_pool['id']})
    for entry in ledger['fields'].values():
        if entry.get('status') == 'running':
            entry['status'] = 'interrupted'
    context = {'src': src, 'work': work, 'ledger': ledger,
               'ledger_path': ledger_path, 'settings': settings,
               'analyse': analyse or _watch_analyse_field, 'settle': settle,
               'source_channels': source_channels,
               'source_origin': min(map(int, source_channels)) if source_channels else None,
               'seen': {},
               'patterns': {}, 'tried': set(), 'warned': set(),
               'manifest': manifest, 'map_sha256': map_sha256,
               'volume_plan': volume_plan,
               'native_series_plan': native_series_plan,
               'series': 'vendor' if vendor is not None else series,
               'vendor': vendor,
               'normalization_pool': normalization_pool,
               'microscope': None}
    if vendor is not None:
        from functools import partial

        context['unreadable'] = partial(_watch_vendor_unreadable, mode=vendor)
        if vendor != 'timelapse' and from_files:
            print('watch_folder: voxel_size_z_um and voxel_size_xy_um are unset; each '
                  "field takes them from its file's metadata when it declares them.")
        print(f'watch_folder: no conversion_map.csv; each TIFF/OME-TIFF stack and '
              f'each position of an ND2, CZI or LIF file or of a per-plane series '
              f'described by metadata.txt, *.companion.ome or Index.xml is one '
              f'field, taken once every plane its metadata declares is present '
              f'and reads whole ({vendor}).')
    if normalization_pool is not None:
        _watch_closed_pool_resume(context)
    _watch_save_ledger(ledger_path, ledger)
    if _watch_truthy(settings.get('microscope_feedback', False)):
        context.update(positions=_microscope_positions(settings),
                       matrix=_microscope_matrix(settings))
        context['microscope'] = _microscope_open(settings, src)
        print(f"watch_folder: events are sent to the "
              f"{settings.get('microscope_driver') or 'simulated'} "
              f"microscope for re-imaging.")
        _microscope_drain(context)
    before = sum(1 for entry in ledger['fields'].values()
                 if entry.get('status') == 'done')
    print(f'watch_folder: watching {src} with pipeline {pipeline}; a file is '
          f'taken {settle:g} s after it stops changing. {before} field(s) '
          f'were analysed before.')
    last_change, last_line = time.time(), None
    try:
        while True:
            checkpoint()
            now = time.time()
            _watch_check_map(context)
            if _watch_observe(context, now):
                last_change = now
            ready, waiting = _watch_ready_fields(context, now)
            line = _watch_status_line(ledger, waiting)
            if normalization_pool is not None:
                ready_count = len(ready)
                ready = _watch_closed_pool_ready(context, ready)
                total = len(normalization_pool['field_order'])
                if ledger['normalization_cohorts'][normalization_pool['id']].get('status') == 'done':
                    line += f'; closed normalization cohort complete: {total}/{total} fields'
                else:
                    line += (f'; closed normalization cohort: {ready_count}/{total} '
                             'fields ready; all declared fields are required before analysis')
            if line != last_line:
                print(line)
                last_line = line
            for _first, key, members, signature in ready:
                checkpoint()
                if normalization_pool is None:
                    _watch_run_field(key, members, signature, context)
                else:
                    _watch_run_closed_pool(key, members, signature, context)
                last_change = time.time()
            if ready:
                continue
            if idle > 0 and time.time() - last_change >= idle:
                print(f'watch_folder: nothing changed for {idle / 60.0:g} '
                      f'min; stopping.')
                break
            deadline = time.time() + poll
            while time.time() < deadline:
                checkpoint()
                time.sleep(min(0.25, max(0.0, deadline - time.time())))
    except PipelineCancelled:
        print('watch_folder: stopped. The record is saved; the next start '
              'continues where this one ended.')
        raise
    finally:
        _watch_save_ledger(ledger_path, ledger)

    fields = ledger['fields']
    done = sorted(key for key, entry in fields.items()
                  if entry.get('status') == 'done')
    failed = sorted(key for key, entry in fields.items()
                    if entry.get('status') == 'failed')
    observed_keys = (set(context.get('vendor_groups') or ()) if vendor is not None else {
        _watch_observed_field_of(name, settings, context['patterns'], context['series'])[0]
        for name in context['seen']})
    incomplete = sorted(
        observed_keys | set(manifest or {}) |
        {key for key, entry in fields.items() if entry.get('status') == 'waiting'})
    incomplete = sorted(set(incomplete) - set(done) - set(failed))
    print(_watch_status_line(ledger, len(incomplete)))
    if incomplete:
        print(f'watch_folder: {len(incomplete)} field(s) never became '
              f'complete: {", ".join(incomplete[:10])}.')
    return {'done': done, 'failed': failed, 'incomplete': incomplete,
            'ledger': ledger_path}


#: The column a multi-plate UMAP carries so a user can colour by source.
#:
#: Deliberately the same name :mod:`spacr.multi_database` uses, so a frame
#: coming out of the UMAP and a frame coming out of the Gate Editor's merge
#: answer "where did this row come from" under one column name. Two names for
#: one idea is how a user ends up unable to compare the two.
UMAP_SOURCE_COLUMN = "source_database"


def _umap_rows_to_read(db_paths, settings):
    """The cells of OPS projects an embedding of ``row_limit`` cells needs.

    ``row_limit`` is a random choice among the cells the exclusions leave. An
    OPS project can hold ten million cells, so the choice is made on the key
    columns and only the chosen cells are read.

    :param db_paths: the measurement databases of the run.
    :param settings: the embedding settings.
    :returns: ``{database: {'where': SQL condition}}``, the extra arguments of
        :func:`spacr.io._read_and_join_tables`; empty when every row is read,
        which is so for every other project.
    """
    from . import store
    from .measurement_store import _is_ops_project, project_of
    from .row_exclusions import exclude_matching_rows, normalize_row_exclusions
    from .utils import map_condition

    if settings.get('row_limit') is None or not all(
            _is_ops_project(path) for path in db_paths):
        return {}
    named = list(normalize_row_exclusions(settings.get('exclude_rows')) or {})
    keys = []
    for number, path in enumerate(db_paths):
        with store.open(project_of(path), verify='none') as opened:
            held = set(opened.columns('cell')['name'])
            stored = [{'plateID': 'plate'}.get(name, name) for name in named]
            if not set(stored) <= held:
                return {}
            wanted = dict.fromkeys(['object_key', 'plate', 'columnID', *stored])
            listed = ', '.join('"' + name.replace('"', '""') + '"' for name in wanted)
            keys.append(opened.sql(f'SELECT {listed} FROM cell').assign(_source=number))
    frame = pd.concat(keys, ignore_index=True)
    frame['plateID'] = frame['plate']
    frame, _notes = exclude_matching_rows(frame, settings.get('exclude_rows'))
    left_out = settings.get('exclude_conditions')
    if left_out:
        left_out = [left_out] if isinstance(left_out, str) else list(left_out)
        condition = frame['columnID'].map({
            value: map_condition(value, neg=settings['neg'], pos=settings['pos'],
                                 mix=settings['mix'])
            for value in frame['columnID'].unique()})
        frame = frame[~condition.isin(left_out)]
    if len(frame) <= int(settings['row_limit']):
        return {}
    frame = frame.sample(n=int(settings['row_limit']), random_state=42)
    rows = {}
    for number, path in enumerate(db_paths):
        mine = frame[frame['_source'] == number]
        parts = []
        for plate, cells in mine.groupby(mine['plate'].astype(str)):
            text = plate.replace("'", "''")
            listed = ', '.join(str(int(key)) for key in cells['object_key'])
            parts.append(f"(CAST(plate AS VARCHAR) = '{text}' AND object_key IN ({listed}))")
        rows[path] = {'where': ' OR '.join(parts) or 'false'}
    return rows


def _umap_source_label(src):
    """A short, readable name for one source root.

    The plate folder's own name, because that is what the user called it and
    what they will look for in a legend -- ``get_db_paths`` appends
    ``measurements/measurements.db`` to it, so the file name is the same for
    every plate and useless as a label.
    """
    text = str(src).rstrip(os.sep + (os.altsep or ''))
    return os.path.basename(text) or text


def _validate_umap_source_db(db_path, tables, require_png_list=True):
    """Fail early — and by name — when a measurements DB cannot back an image UMAP.

    :func:`generate_image_umap` joins the requested feature ``tables`` against
    ``png_list`` on ``png_list.cell_id`` and then reads ``png_path`` off the
    result. Every way that can go wrong used to surface far downstream as an
    exception that named neither the database nor the column:

    * ``png_list`` without ``cell_id`` → ``KeyError("['cell_id'] not in index")``
      raised inside :func:`spacr.io._read_and_join_tables`;
    * no ``png_list`` table at all → ``KeyError('png_path')`` in this function;
    * an empty / never-measured database → ``UnboundLocalError: local variable
      'image_paths' referenced before assignment`` from
      :func:`spacr.utils.correct_paths`.

    Feature tables stay optional (a run without a pathogen channel has no
    ``pathogen`` table and :func:`spacr.io._read_and_join_tables` just skips
    it), but the join is anchored on ``cell``, so a requested ``cell`` table
    that is absent is fatal too.

    ``png_list`` is only required when the crops come out of the PNG folder.
    With ``crop_source='merged'`` the thumbnails are cut out of
    ``merged/*.npy`` on demand and the object table alone carries everything
    that needs — ``object_label`` and ``path_name`` — so requiring a table
    that run never wrote would be refusing a database that is complete.

    :param db_path: path of a ``measurements/measurements.db``.
    :param tables: table names the caller asked to embed, including
        ``'png_list'``.
    :param require_png_list: demand ``png_list`` and its two columns. False
        when the crops are being cut on demand.
    :returns: None.
    :raises ValueError: naming ``db_path`` and exactly what is missing.
    """
    from .measurement_store import exists as _measurements_exist
    if not _measurements_exist(db_path):
        raise ValueError(
            f"generate_image_umap: no measurements database at {db_path}. "
            "Run the Measure module on this source folder (with save_png "
            "enabled) before embedding it.")

    from .database_concurrency import connect as _connect_database

    conn = _connect_database(db_path)
    try:
        present = {row[0] for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        png_cols = ({row[1] for row in conn.execute(
            "PRAGMA table_info('png_list')").fetchall()}
            if 'png_list' in present else set())
    finally:
        conn.close()

    present_desc = ', '.join(sorted(present)) if present else 'none'

    if require_png_list:
        if 'png_list' not in present:
            raise ValueError(
                f"generate_image_umap: {db_path} has no 'png_list' table, which "
                "supplies the single-object PNG paths the embedding plots. "
                f"Tables present: {present_desc}. Re-run the Measure module with "
                "save_png=True, or set crop_source='merged' to cut the crops "
                "out of merged/*.npy instead.")

        missing_cols = [c for c in ('cell_id', 'png_path') if c not in png_cols]
        if missing_cols:
            raise ValueError(
                f"generate_image_umap: the 'png_list' table in {db_path} is "
                f"missing the column(s) {', '.join(missing_cols)}. 'cell_id' is "
                "the key the object features are joined on and 'png_path' is the "
                f"crop location. Columns present: {', '.join(sorted(png_cols))}. "
                "Re-run the Measure module with save_png=True to rebuild png_list.")

    feature_tables = [t for t in tables if t != 'png_list']
    found = [t for t in feature_tables if t in present]
    if not found:
        raise ValueError(
            f"generate_image_umap: none of the requested feature tables "
            f"({', '.join(feature_tables) or 'none requested'}) exist in "
            f"{db_path}. Tables present: {present_desc}.")
    if 'cell' in feature_tables and 'cell' not in present:
        raise ValueError(
            f"generate_image_umap: {db_path} has no 'cell' table. The "
            "object join is anchored on cell objects, so nucleus/pathogen/"
            "cytoplasm features alone cannot be embedded. "
            f"Tables present: {present_desc}.")


def generate_image_umap(settings=None, return_fig=False):
    """Reduce per-object features and plot the resulting 2-D embedding.

    Reads measurements from the SQLite backend(s), applies preprocessing and
    dimensionality reduction, clusters the embedding, and renders scatter/grid
    plots of the resulting clusters.

    The thumbnails overlaid on the embedding come from whichever crop source
    ``crop_source`` names: ``'png'`` (and ``'auto'`` wherever a crop folder
    exists) reads the pre-generated PNGs, ``'merged'`` (and ``'auto'`` with no
    folder) cuts each one out of ``merged/*.npy`` on demand through
    :mod:`spacr.crops`, so the embedding can be drawn on a project that never
    kept a crop folder — ``png_list`` is not required in that case. Either way
    the pixels arrive through :mod:`spacr.crops`, so a legacy (pre-341f446)
    crop folder is channel-corrected on load and the montage shows the same
    image the Annotate screen does.

    With ``umap_source='ops_profiles'`` (alpha, item 918) the input is OPS
    gene (and guide) profiles instead of measurements: the call is handed to
    :func:`spacr.ops_image_umap.run_ops_image_umap`, which clusters the full
    profiles, labels clusters by enrichment and shows medoid-cell raw crops
    around a display-only UMAP layout.

    :param settings: Configuration dict; canonicalized via
        :func:`spacr.settings.set_default_umap_image_settings`. Common keys:
        ``src``, ``tables``, ``row_limit``, ``clustering``,
        ``reduction_method`` (UMAP, t-SNE, PCA, Isomap or Spectral),
        ``embedding_by_controls``, ``col_to_compare``, ``pos``, ``neg``,
        ``plot_images``, ``save_figure``, ``exclude``, ``crop_source``.
    :param return_fig: When True, return the Matplotlib figure instead of the
        annotated DataFrame.
    :returns: DataFrame of the input rows plus a ``cluster`` column, or a
        Matplotlib ``Figure`` when ``return_fig`` is True; for
        ``umap_source='ops_profiles'`` the summary dict
        :func:`spacr.ops_image_umap.run_ops_image_umap` returns. With
        ``remove_cluster_noise`` the noise objects are dropped from the frame
        as well as from the embedding, so the two always describe the same
        objects.
    :raises ValueError: when a source has no usable ``measurements.db`` — see
        :func:`_validate_umap_source_db` for exactly what is required.
    :raises NotImplementedError: when ``resnet_features`` is set; embedding
        raw crops with ResNet features is not implemented.
    """
 
    if settings is None:
        settings = {}
    from .io import _read_and_join_tables
    from .utils import get_db_paths, preprocess_data, reduction_and_clustering, remove_noise, generate_colors, correct_paths, plot_embedding, plot_clusters_grid, cluster_feature_analysis, map_condition
    from .settings import set_default_umap_image_settings
    from .batch_correction import correction_kwargs
    settings = set_default_umap_image_settings(settings)
    if settings.get('umap_source') == 'ops_profiles':
        from .ops_image_umap import run_ops_image_umap
        return run_ops_image_umap(settings)

    reduction_method = str(settings.get('reduction_method', 'umap')).lower()
    reducer_options = {
        'tsne': {
            'perplexity': settings['tsne_perplexity'],
            'learning_rate': settings['tsne_learning_rate'],
            'early_exaggeration': settings['tsne_early_exaggeration'],
            'max_iter': settings['tsne_max_iter'],
        },
        'pca': {
            'whiten': settings['pca_whiten'],
            'svd_solver': settings['pca_svd_solver'],
        },
        'isomap': {
            'n_neighbors': settings['isomap_n_neighbors'],
            'path_method': settings['isomap_path_method'],
        },
        'spectral': {
            'affinity': settings['spectral_affinity'],
            'n_neighbors': settings['spectral_n_neighbors'],
        },
    }.get(reduction_method, {})
    reducer_runtime = {
        'reducer_options': reducer_options,
        'prefer_gpu': bool(settings.get('gpu', False)),
        'random_seed': int(settings.get('random_seed', 42)),
    }

    if isinstance(settings['src'], str):
        settings['src'] = [settings['src']]

    if settings['plot_images'] is False:
        settings['black_background'] = False

    if settings['color_by']:
        settings['remove_cluster_noise'] = False
        settings['plot_outlines'] = False
        settings['smooth_lines'] = False

    print(f'Generating Image UMAP ...')
    settings_df = pd.DataFrame(list(settings.items()), columns=['Key', 'Value'])
    settings_dir = os.path.join(settings['src'][0],'settings')
    settings_csv = os.path.join(settings_dir,'embedding_settings.csv')
    os.makedirs(settings_dir, exist_ok=True)
    settings_df.to_csv(settings_csv, index=False)
    from .utils import pretty_print_settings
    pretty_print_settings(settings, title="Image UMAP Settings")

    db_paths = get_db_paths(settings['src'])
    tables = settings['tables'] + ['png_list']
    all_df = pd.DataFrame()

    if len(db_paths) > 1:
        try:
            from .multi_database import describe_merge
            _plan = describe_merge(db_paths, 'cell')
            if _plan.colliding_plates:
                _detail = '; '.join(
                    f"{plate!r} in {', '.join(labels)}"
                    for plate, labels in sorted(_plan.colliding_plates.items()))
                print(f"WARNING: the same plate id appears in more than one "
                      f"source database, so objects from different runs share "
                      f"one key and every per-well number below is computed "
                      f"over both at once: {_detail}. Rename the plates, or "
                      f"colour by '{UMAP_SOURCE_COLUMN}' to see which is "
                      f"which.")
        except Exception:
            pass
    from .io import open_crop_source, crop_refs_for_rows, CROP_REF_COLUMN
    crop_object = 'cell'
    chosen_rows = _umap_rows_to_read(db_paths, settings)

    for i,db_path in enumerate(db_paths):
        source = open_crop_source(settings, settings['src'][i],
                                  object_type=crop_object,
                                  verbose=bool(settings.get('verbose', True)))
        on_demand = source is not None and getattr(source, 'kind', 'png') != 'png'
        _validate_umap_source_db(db_path, tables,
                                 require_png_list=not on_demand)
        df = _read_and_join_tables(db_path, table_names=tables,
                                   require_crops=False,
                                   **chosen_rows.get(db_path, {}))
        df['_spacr_umap_db_path'] = db_path
        df[UMAP_SOURCE_COLUMN] = _umap_source_label(settings['src'][i])
        df['_spacr_umap_db_png_path'] = (
            df['png_path'] if 'png_path' in df.columns else None)
        df, image_paths_tmp = correct_paths(df, settings['src'][i])
        if source is not None and settings['plot_images']:
            df[CROP_REF_COLUMN] = crop_refs_for_rows(source, df,
                                                     object_type=crop_object)
        all_df = pd.concat([all_df, df], axis=0)

    from .row_exclusions import exclude_matching_rows
    all_df, exclusion_notes = exclude_matching_rows(
        all_df, settings.get("exclude_rows"))
    if settings.get("verbose"):
        for note in exclusion_notes:
            print(note)

    all_df['cond'] = all_df['columnID'].apply(map_condition, neg=settings['neg'], pos=settings['pos'], mix=settings['mix'])

    if settings['exclude_conditions']:
        if isinstance(settings['exclude_conditions'], str):
            settings['exclude_conditions'] = [settings['exclude_conditions']]
        row_count_before = len(all_df)
        all_df = all_df[~all_df['cond'].isin(settings['exclude_conditions'])]
        if settings['verbose']:
            print(f'Excluded {row_count_before - len(all_df)} rows after excluding: {settings["exclude_conditions"]}, rows left: {len(all_df)}')

    if settings['row_limit'] is not None:
        n_rows = min(int(settings['row_limit']), len(all_df))
        if n_rows < settings['row_limit']:
            print(f"row_limit={settings['row_limit']} exceeds the {len(all_df)} "
                  f"rows available; using all {len(all_df)}.")
        all_df = all_df.sample(n=n_rows, random_state=42)

    if CROP_REF_COLUMN in all_df.columns:
        image_paths = all_df[CROP_REF_COLUMN].to_list()
        all_df = all_df.drop(columns=[CROP_REF_COLUMN])
    elif 'png_path' in all_df.columns:
        image_paths = all_df['png_path'].to_list()
    else:
        print("No crop source and no 'png_path' column; plotting points only.")
        image_paths = None
        settings['plot_images'] = False

    if settings['embedding_by_controls']:
        
        col_to_compare = all_df[settings['col_to_compare']].reset_index(drop=True)
        print(col_to_compare)
            
        numeric_data = preprocess_data(
            all_df, settings['filter_by'],
            settings['remove_highly_correlated'], settings['log_data'],
            settings['exclude'],
            batch_covariate_column=settings.get('batch_covariate_column'),
            batch_combat_mean_only=bool(
                settings.get('batch_combat_mean_only', False)),
            **correction_kwargs(
                settings,
                default_control_column=settings.get('col_to_compare'),
                default_control_values=settings.get('neg'),
            ),
        )

        numeric_data_df = pd.DataFrame(numeric_data)

        numeric_data_df = numeric_data_df.reset_index(drop=True)

        numeric_data_df[settings['col_to_compare']] = col_to_compare

        positive_control_df = numeric_data_df[numeric_data_df[settings['col_to_compare']] == settings['pos']].copy()
        negative_control_df = numeric_data_df[numeric_data_df[settings['col_to_compare']] == settings['neg']].copy()
        control_numeric_data_df = pd.concat([positive_control_df, negative_control_df])

        numeric_data_df = numeric_data_df.drop(columns=[settings['col_to_compare']])
        control_numeric_data_df = control_numeric_data_df.drop(columns=[settings['col_to_compare']])

        numeric_data = numeric_data_df.values
        control_numeric_data = control_numeric_data_df.values

        _, _, reducer = reduction_and_clustering(control_numeric_data, settings['n_neighbors'], settings['min_dist'], settings['metric'], settings['eps'], settings['min_samples'], settings['clustering'], settings['reduction_method'], settings['verbose'], n_jobs=settings['n_jobs'], mode='fit', model=False, **reducer_runtime)
        
        numeric_data = preprocess_data(
            all_df, settings['filter_by'],
            settings['remove_highly_correlated'], settings['log_data'],
            settings['exclude'],
            batch_covariate_column=settings.get('batch_covariate_column'),
            batch_combat_mean_only=bool(
                settings.get('batch_combat_mean_only', False)),
            **correction_kwargs(
                settings,
                default_control_column=settings.get('col_to_compare'),
                default_control_values=settings.get('neg'),
            ),
        )
        embedding, labels, reducer = reduction_and_clustering(numeric_data, settings['n_neighbors'], settings['min_dist'], settings['metric'], settings['eps'], settings['min_samples'], settings['clustering'], settings['reduction_method'], settings['verbose'], n_jobs=settings['n_jobs'], mode=None, model=reducer, **reducer_runtime)

    else:
        numeric_data = preprocess_data(
            all_df, settings['filter_by'],
            settings['remove_highly_correlated'], settings['log_data'],
            settings['exclude'],
            batch_covariate_column=settings.get(
                'batch_covariate_column'),
            batch_combat_mean_only=bool(
                settings.get('batch_combat_mean_only', False)),
            **correction_kwargs(
                settings,
                default_control_column=settings.get('col_to_compare'),
                default_control_values=settings.get('neg'),
            ),
        )
        embedding, labels, reducer = reduction_and_clustering(numeric_data, settings['n_neighbors'], settings['min_dist'], settings['metric'], settings['eps'], settings['min_samples'], settings['clustering'], settings['reduction_method'], settings['verbose'], n_jobs=settings['n_jobs'], **reducer_runtime)
    
    clusters_found = (
        len(labels) > 0 and np.any(np.asarray(labels) != -1)
    )
    if settings['remove_cluster_noise']:
        keep = np.asarray(labels) != -1
        if keep.any():
            embedding, labels = remove_noise(embedding, labels)
            if image_paths is not None:
                image_paths = [p for p, k in zip(image_paths, keep) if k]
            all_df = all_df[keep].reset_index(drop=True)
        else:
            labels = np.ones(len(all_df), dtype=int)

    cluster_labels = np.asarray(labels).copy()

    records = []
    point_count = len(embedding)
    rows_for_payload = all_df.reset_index(drop=True).iloc[:point_count]
    if len(cluster_labels) == 0 and point_count:
        cluster_labels = np.ones(point_count, dtype=int)
    elif len(cluster_labels) != point_count:
        raise ValueError(
            "Embedding, cluster labels, and source rows lost alignment: "
            f"{point_count} points but {len(cluster_labels)} labels.")

    if settings['color_by'] in ('gene', 'sgRNA') and all_df[settings['color_by']].isna().any():
        all_df[settings['color_by']] = all_df[settings['color_by']].fillna('no genotype')
    plot_labels = (
        all_df[settings['color_by']].reset_index(drop=True)
        if settings['color_by'] else cluster_labels
    )
    colors = generate_colors(
        len(np.unique(plot_labels)), settings['black_background'])

    for point_index, row in rows_for_payload.iterrows():
        image = (image_paths[point_index]
                 if image_paths is not None and point_index < len(image_paths)
                 else None)
        db_path = row.get('_spacr_umap_db_path')
        db_png_path = row.get('_spacr_umap_db_png_path')
        if pd.isna(db_path):
            db_path = None
        if pd.isna(db_png_path):
            db_png_path = None
        records.append({
            'image': image,
            'display_name': str(image) if image is not None else '',
            'db_path': db_path,
            'db_png_path': db_png_path,
            'prcfo': row.get('prcfo'),
        })
    interactive_payload = {
        'embedding': np.asarray(embedding),
        'labels': cluster_labels,
        'reduction_method': reduction_method,
        'backend': str(getattr(reducer, '_spacr_backend', 'cpu')),
        'records': records,
        'plot_labels': np.asarray(plot_labels),
        'display': {
            'point_size': settings['dot_size'],
            'point_color': settings['point_color'],
            'point_alpha': settings['point_alpha'],
            'outline_width': settings['outline_width'],
            'canvas_width': settings['umap_canvas_width'],
            'sidebar_width': settings['umap_sidebar_width'],
        },
        'settings': {key: value for key, value in settings.items()
                     if not str(key).startswith('_')},
        'theme_colors': settings.get('_plot_theme'),
    }

    theme_colors = settings.get('_plot_theme')
    umap_plt = plot_embedding(
        embedding, image_paths, plot_labels, settings['image_nr'],
        settings['img_zoom'], colors, settings['plot_by_cluster'],
        settings['plot_outlines'], settings['plot_points'],
        settings['plot_images'], settings['smooth_lines'],
        settings['black_background'], settings['figuresize'],
        settings['dot_size'], settings['remove_image_canvas'],
        settings['verbose'], interactive_payload=interactive_payload,
        theme_colors=theme_colors, point_color=settings['point_color'],
        point_alpha=settings['point_alpha'],
        outline_width=settings['outline_width'],
    )
    if settings['plot_cluster_grids'] and settings['plot_images']:
        grid_plt = plot_clusters_grid(embedding, plot_labels, settings['image_nr'], image_paths, colors, settings['figuresize'], settings['black_background'], settings['verbose'], theme_colors=theme_colors)
    
    if settings['save_figure']:
        results_dir = _layout_reports_dir(settings['src'][0])
        os.makedirs(results_dir, exist_ok=True)
        reduction_method = settings['reduction_method'].upper()
        embedding_path = os.path.join(results_dir, f'{reduction_method}_embedding.pdf')
        embedding_path = save_figure(umap_plt, embedding_path)
        print(f'Saved {reduction_method} embedding to {embedding_path} and grid to {embedding_path}')
        if settings['plot_cluster_grids'] and settings['plot_images'] and grid_plt is not None:
            grid_path = os.path.join(results_dir, f'{reduction_method}_grid.pdf')
            grid_path = save_figure(grid_plt, grid_path)
            print(f'Saved {reduction_method} embedding to {embedding_path} and grid to {grid_path}')

    all_df['cluster'] = cluster_labels
    if not clusters_found:
        print("No clusters found. Consider reducing 'min_samples' or increasing 'eps' for DBSCAN.")

    all_df = all_df.drop(
        columns=['_spacr_umap_db_path', '_spacr_umap_db_png_path'],
        errors='ignore')

    results_dir = _layout_reports_dir(settings['src'][0])
    results_csv = os.path.join(results_dir,'embedding_results.csv')
    os.makedirs(results_dir, exist_ok=True)
    all_df.to_csv(results_csv, index=False)
    print(f'Results saved to {results_csv}')

    if settings['analyze_clusters'] and all_df['cluster'].nunique(dropna=True) >= 2:
        combined_results = cluster_feature_analysis(all_df)
        results_dir = _layout_reports_dir(settings['src'][0])
        cluster_results_csv = os.path.join(results_dir,'cluster_results.csv')
        os.makedirs(results_dir, exist_ok=True)
        combined_results.to_csv(cluster_results_csv, index=False)
        print(f'Cluster results saved to {cluster_results_csv}')
    elif settings['analyze_clusters']:
        print(
            "Cluster analysis skipped: at least two clusters are required "
            "for between-cluster statistical tests.")

    fig = umap_plt.gcf() if hasattr(umap_plt, "gcf") else plt.gcf()


    if return_fig:
        return fig
    return all_df

def reducer_hyperparameter_search(settings=None, reduction_params=None, dbscan_params=None, kmeans_params=None, save=False, show=True, return_fig=False):
    """Sweep UMAP/tSNE and DBSCAN/KMeans hyperparameters over the feature table.

    Renders a grid of embeddings, one cell per (reduction, clustering) pair, so
    the caller can compare the effect of each parameter combination.

    :param settings: Config dict; canonicalized via
        :func:`spacr.settings.set_default_umap_image_settings`.
    :param reduction_params: Dict or list of dicts of parameters for the
        reduction method. Presence of ``n_neighbors`` selects UMAP,
        ``perplexity`` selects tSNE.
    :param dbscan_params: Dict or list of DBSCAN parameter dicts (each with
        ``eps`` and ``min_samples``).
    :param kmeans_params: Dict or list of KMeans parameter dicts.
    :param save: When True, save the grid figure to ``<src>/results``.
    :param show: When True and not saving, call ``plt.show``.
    :param return_fig: When True, return the Matplotlib figure.
    :returns: The figure when ``return_fig`` is True, otherwise None.
    :raises ValueError: when ``reduction_params`` is missing or empty, when it
        contains neither ``n_neighbors`` nor ``perplexity``, when it mixes the
        two, or when ``settings['reduction_method']`` is neither UMAP nor
        tSNE. All four are checked before any data is read.
    """
    
    if settings is None:
        settings = {}
    from .io import _read_and_join_tables
    from .utils import get_db_paths, preprocess_data, search_reduction_and_clustering, generate_colors, map_condition
    from .settings import set_default_umap_image_settings

    settings = set_default_umap_image_settings(settings)
    pointsize = settings['dot_size']
    if isinstance(dbscan_params, dict):
        dbscan_params = [dbscan_params]

    if isinstance(kmeans_params, dict):
        kmeans_params = [kmeans_params]

    if isinstance(reduction_params, dict):
        reduction_params = [reduction_params]

    if not reduction_params:
        raise ValueError(
            "reducer_hyperparameter_search: reduction_params is required. "
            "Pass a dict (or list of dicts) containing 'n_neighbors' to sweep "
            "UMAP or 'perplexity' to sweep tSNE.")

    wants_umap = any('n_neighbors' in param for param in reduction_params)
    wants_tsne = any('perplexity' in param for param in reduction_params)

    if wants_umap and wants_tsne:
        raise ValueError("Reduction parameters must include 'n_neighbors' for UMAP or 'perplexity' for tSNE, not both.")
    elif wants_umap:
        reduction_method = 'umap'
    elif wants_tsne:
        reduction_method = 'tsne'
    else:
        raise ValueError(
            "Reduction parameters must include 'n_neighbors' for UMAP or "
            f"'perplexity' for tSNE; got {reduction_params}.")


    if str(settings['reduction_method']).lower() not in ('umap', 'tsne'):
        raise ValueError(f"Unsupported reduction method: {settings['reduction_method']}. Supported methods are 'UMAP' and 'tSNE'")

    if settings['reduction_method'].lower() != reduction_method:
        settings['reduction_method'] = reduction_method
        print(f'Changed reduction method to {reduction_method} based on the provided parameters.')

    if settings['verbose']:
        display(pd.DataFrame(list(settings.items()), columns=['Key', 'Value']))

    db_paths = get_db_paths(settings['src'])
    
    tables = settings['tables']
    all_df = pd.DataFrame()
    chosen_rows = _umap_rows_to_read(db_paths, settings)
    for db_path in db_paths:
        df = _read_and_join_tables(db_path, table_names=tables,
                                   **chosen_rows.get(db_path, {}))
        all_df = pd.concat([all_df, df], axis=0)

    from .row_exclusions import exclude_matching_rows
    all_df, exclusion_notes = exclude_matching_rows(
        all_df, settings.get("exclude_rows"))
    if settings.get("verbose"):
        for note in exclusion_notes:
            print(note)

    all_df['cond'] = all_df['columnID'].apply(map_condition, neg=settings['neg'], pos=settings['pos'], mix=settings['mix'])

    if settings['exclude_conditions']:
        if isinstance(settings['exclude_conditions'], str):
            settings['exclude_conditions'] = [settings['exclude_conditions']]
        row_count_before = len(all_df)
        all_df = all_df[~all_df['cond'].isin(settings['exclude_conditions'])]
        if settings['verbose']:
            print(f'Excluded {row_count_before - len(all_df)} rows after excluding: {settings["exclude_conditions"]}, rows left: {len(all_df)}')

    if settings['row_limit'] is not None:
        n_rows = min(int(settings['row_limit']), len(all_df))
        if n_rows < settings['row_limit']:
            print(f"row_limit={settings['row_limit']} exceeds the {len(all_df)} "
                  f"rows available; using all {len(all_df)}.")
        all_df = all_df.sample(n=n_rows, random_state=42)

    from .batch_correction import correction_kwargs
    numeric_data = preprocess_data(
        all_df, settings['filter_by'], settings['remove_highly_correlated'],
        settings['log_data'], settings['exclude'],
        batch_covariate_column=settings.get('batch_covariate_column'),
        batch_combat_mean_only=bool(
            settings.get('batch_combat_mean_only', False)),
        **correction_kwargs(
            settings,
            default_control_column=settings.get('col_to_compare'),
            default_control_values=settings.get('neg'),
        ),
    )

    clustering_params = []
    if dbscan_params:
        for param in dbscan_params:
            param['method'] = 'dbscan'
            clustering_params.append(param)
    if kmeans_params:
        for param in kmeans_params:
            param['method'] = 'kmeans'
            clustering_params.append(param)

    print('Testing parameters:', reduction_params)
    print('Testing clustering parameters:', clustering_params)

    grid_rows = len(reduction_params)
    grid_cols = len(clustering_params)

    fig_width = grid_cols*10
    fig_height = grid_rows*10

    with figure_style(theme_target()):
        fig, axs = plt.subplots(grid_rows, grid_cols, figsize=(fig_width, fig_height))
        from .figures.bundle import _register_figure_data
        _register_figure_data(fig, None, kind="image", title="Reducer hyperparameter search")

        axs = np.atleast_1d(axs)
    
        for i, reduction_param in enumerate(reduction_params):
            for j, clustering_param in enumerate(clustering_params):
                if len(clustering_params) <= 1:
                    axs[i].axis('off')
                    ax = axs[i]
                elif len(reduction_params) <= 1:
                    axs[j].axis('off')
                    ax = axs[j]
                else:
                    ax = axs[i, j]

                if settings['reduction_method'].lower() == 'umap':
                    n_neighbors = reduction_param.get('n_neighbors', 15)

                    if isinstance(n_neighbors, float):
                        n_neighbors = int(n_neighbors * len(numeric_data))

                    min_dist = reduction_param.get('min_dist', 0.1)
                    embedding, labels = search_reduction_and_clustering(numeric_data, n_neighbors, min_dist, settings['metric'], 
                                                                        clustering_param.get('eps', 0.5), clustering_param.get('min_samples', 5), 
                                                                        clustering_param['method'], settings['reduction_method'], settings['verbose'], reduction_param, n_jobs=settings['n_jobs'])
                
                else:
                    perplexity = reduction_param.get('perplexity', 30)

                    if isinstance(perplexity, float):
                        perplexity = int(perplexity * len(numeric_data))

                    embedding, labels = search_reduction_and_clustering(numeric_data, perplexity, 0.1, settings['metric'],
                                                                        clustering_param.get('eps', 0.5), clustering_param.get('min_samples', 5),
                                                                        clustering_param['method'], settings['reduction_method'], settings['verbose'], reduction_param, n_jobs=settings['n_jobs'])

                if settings['color_by']:
                    unique_groups = all_df[settings['color_by']].unique()
                    colors = generate_colors(len(unique_groups), False)
                    for group, color in zip(unique_groups, colors):
                        indices = all_df[settings['color_by']] == group
                        ax.scatter(embedding[indices, 0], embedding[indices, 1], s=pointsize, label=f"{group}", color=color)
                else:
                    unique_labels = np.unique(labels)
                    colors = generate_colors(len(unique_labels), False)
                    for label, color in zip(unique_labels, colors):
                        ax.scatter(embedding[labels == label, 0], embedding[labels == label, 1], s=pointsize, label=f"Cluster {label}", color=color)

                ax.set_title(f"{settings['reduction_method']} {reduction_param}\n{clustering_param['method']} {clustering_param}")
                ax.legend()

        plt.tight_layout()
        if save:
            results_dir = _layout_reports_dir(settings['src'])
            os.makedirs(results_dir, exist_ok=True)
            save_figure(plt.gcf(),
                        os.path.join(results_dir, 'hyperparameter_search'))
        if return_fig:
            return fig
        if show and not save:
            _show_if_interactive()
        return

def _finite_ratio(numerator, denominator):
    """Divide aligned Series while representing invalid observations as NaN.

    Statistical and plotting code treats infinity as a number, so unchecked
    intensity ratios can turn a zero denominator into an apparently extreme
    biological effect.  Missing/non-numeric/non-finite inputs and zero
    denominators are undefined observations, not zeroes and not infinities.
    """
    numerator = pd.to_numeric(numerator, errors='coerce')
    denominator = pd.to_numeric(denominator, errors='coerce')
    valid = (
        np.isfinite(numerator)
        & np.isfinite(denominator)
        & denominator.ne(0)
    )
    result = pd.Series(np.nan, index=numerator.index, dtype=float)
    result.loc[valid] = numerator.loc[valid] / denominator.loc[valid]
    return result


def generate_screen_graphs(settings):
    """Build recruitment-metric summary graphs per source and for the combined data.

    Reads per-object measurements, annotates conditions, computes the recruitment
    metric, and generates one plot per source folder plus one combined plot.

    :param settings: Config dict with keys ``src`` (path or list of paths),
        ``tables``, ``cells``, ``controls``, ``controls_loc``, ``graph_type``,
        ``summary_func``, ``y_axis_start``, ``error_bar_type``, ``theme``,
        ``representation``, ``nuclei_limit``, ``pathogen_limit``.
    :returns: None. Figures and CSVs are written under each source's
        ``results/`` folder.
    """
    
    from .plot import spacrGraph
    from .io import _read_and_merge_data, _separate_equal_plates
    from.utils import annotate_conditions

    if isinstance(settings['src'], str):
        srcs = [settings['src']]
    else:
        srcs = settings['src']

    from .measurement_store import _require_parasites
    _require_parasites(srcs, 'Recruitment')
    all_df = pd.DataFrame()
    figs = []
    results = []
    field_keys = set()

    for number, src in enumerate(srcs, start=1):
        db_loc = [os.path.join(src, 'measurements', 'measurements.db')]
        
        df, _ = _read_and_merge_data(db_loc, settings['tables'], verbose=True, nuclei_limit=settings['nuclei_limit'], pathogen_limit=settings['pathogen_limit'])
        
        _separate_equal_plates([df], field_keys, number, src)
        df = annotate_conditions(df, cells=settings['cells'], cell_loc=None, pathogens=settings['controls'], pathogen_loc=settings['controls_loc'], treatments=None, treatment_loc=None)
        
        df['recruitment'] = _finite_ratio(
            df['pathogen_channel_1_mean_intensity'],
            df['cytoplasm_channel_1_mean_intensity'])
                
        all_df = pd.concat([all_df, df], ignore_index=True)
    
        plotter = spacrGraph(df,
                             grouping_column='pathogen',
                             data_column='recruitment',
                             graph_type=settings['graph_type'],
                             summary_func=settings['summary_func'],
                             y_lim=[settings['y_axis_start'], None],
                             error_bar_type=settings['error_bar_type'],
                             theme=settings['theme'],
                             representation=settings['representation'])

        plotter.create_plot()
        fig = plotter.get_figure()
        results_df = plotter.get_results()
        
        figs.append(fig)
        results.append(results_df)
    
    plotter = spacrGraph(all_df,
                         grouping_column='pathogen',
                         data_column='recruitment',
                         graph_type=settings['graph_type'],
                         summary_func=settings['summary_func'],
                         y_lim=[settings['y_axis_start'], None],
                         error_bar_type=settings['error_bar_type'],
                         theme=settings['theme'],
                         representation=settings['representation'])

    plotter.create_plot()
    fig = plotter.get_figure()
    results_df = plotter.get_results()
    
    figs.append(fig)
    results.append(results_df)
    
    for i, fig in enumerate(figs):
        res = results[i]
        
        if i < len(srcs):
            source = srcs[i]
        else:
            source = srcs[0]

        dst = _layout_reports_dir(source)
        print(f"Savings results to {dst}")
        os.makedirs(dst, exist_ok=True)
        
        save_figure(fig, os.path.join(
            dst,
            f"figure_controls_{i}_{settings['representation']}"
            f"_{settings['summary_func']}_{settings['graph_type']}"))
        res.to_csv(os.path.join(dst, f"results_controls_{i}_{settings['representation']}_{settings['summary_func']}_{settings['graph_type']}.csv"), index=False)

    return
