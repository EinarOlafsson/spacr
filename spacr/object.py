"""Object segmentation, filtering, mask generation, and post-processing."""

from .project_layout import classic_dir as _layout_dir
import os, torch, time
from .project_layout import classic_project as _layout_project
import contextvars
import threading

from . import _gc as gc
from .mask_io import _as_uint16_mask
from .measure import _fill_holes_smaller_than, _remove_objects_smaller_than

from . import accelerator
import numpy as np

from ._gpu_governor import _take_tile_batches
from ._mask_batches import _open_batch as open_mask_batch, _record_field_tiles
from .image_store import (_mask_exists, _mask_folder_exists, _prepare_mask_folder,
                          _read_mask, _write_mask)
import pandas as pd
from multiprocessing import cpu_count
from .resource_log import _parallel_pool as Pool
try:
    from IPython.display import display
except Exception:
    def display(*args, **kwargs):
        """Discard display payloads when IPython's helper is unavailable."""
        pass
import warnings
from cellpose import models as cp_models

from functools import partial
from contextlib import contextmanager
from skimage.segmentation import watershed
from skimage.measure import label as sk_label, regionprops
from scipy.ndimage import distance_transform_edt
from skimage.filters import (threshold_otsu,threshold_local,frangi,sato,meijering,gaussian,difference_of_gaussians,apply_hysteresis_threshold)
from skimage.feature import blob_log, blob_dog, peak_local_max
from skimage.morphology import (
    closing, dilation, disk, opening, skeletonize, white_tophat,
)
from skimage.exposure import equalize_adapthist
from skimage.restoration import rolling_ball

warnings.filterwarnings("ignore", message="3D stack used, but stitch_threshold=0 and do_3D=False, so masks are made per plane only")


def _eval_diameter(raw, object_type="", default=None, *, estimates=False):
    """The diameter to hand Cellpose's ``eval``.

    Cellpose tests ``diameter > 0``, so a value that reaches it as a STRING
    raises ``TypeError: '>' not supported between instances of 'str' and
    'int'`` -- and it raises inside the segmentation call, after the run has
    already spent minutes loading and normalising plates. Every route into
    this setting that is not a Python literal produces a string: a number
    typed into the GUI, and any settings CSV.

    One rule for every route (item 696), the one
    :func:`spacr.object_settings_table._resolved_diameter` states:

    * a number is that number, as a float;
    * 0 and "auto" (any case) are Cellpose estimating the size: ``0.0``
      for a model with a size model (``estimates``, Cellpose 3) and
      ``None`` for Cellpose-SAM, which has none and segments at native
      scale;
    * blank is ``default``, the object's magnification diameter. A caller
      with no default gets ``None`` (native scale).

    An unparseable value is reported and treated as blank, which is what
    `_get_object_settings` has always done for this field.

    :param raw: the object's diameter setting.
    :param object_type: the object, for the message.
    :param default: the magnification default for a blank diameter.
    :param estimates: whether the model estimates a size at diameter 0.
    :returns: a positive float, ``0.0`` or ``None``.
    """
    from .object_settings_table import _diameter_for_eval, _diameter_setting

    try:
        value = _diameter_setting(raw)
    except ValueError:
        from .qt.i18n import tr

        print(tr("{setting} must be a positive number, 0 or 'auto', got "
                 "{value}; using the magnification default instead",
                 setting=f'{object_type}_diameter', value=repr(raw)))
        value = None
    if value is None:
        return None if default is None else float(default)
    return _diameter_for_eval(value, estimates=estimates)


def _estimates_per_image(settings, object_type):
    """Whether ``object_type``'s diameter is estimated on each image.

    :func:`spacr.object_settings_table._estimates_diameter_per_image`
    answers; it lives there beside the other diameter rules.
    """
    from .object_settings_table import _estimates_diameter_per_image

    return _estimates_diameter_per_image(settings, object_type)


def _first_mask(masks):
    """The one label image of a one-image ``eval`` answer."""
    if isinstance(masks, np.ndarray) and masks.ndim == 2:
        return masks
    return np.asarray(masks[0])


def _diameter_configuration(model, settings, object_type, keywords, mode):
    """Bind a diameter to effective inference options and actual model bytes."""
    from .model_zoo import sha256_file

    identity = {'class': f'{type(model).__module__}.{type(model).__qualname__}'}
    paths = []
    wrapped = getattr(model, '_model', None)
    for owner in (model, wrapped, getattr(wrapped, 'cp', None),
                  getattr(wrapped, 'sz', None)):
        if owner is None:
            continue
        for name in ('model', 'pretrained_model', 'pretrained_size',
                     'model_type', 'name'):
            value = getattr(owner, name, None)
            if isinstance(value, (str, os.PathLike)):
                text = os.fspath(value)
                identity.setdefault(name, os.path.abspath(text) if os.path.isfile(text) else text)
                if os.path.isfile(text) and text not in paths:
                    paths.append(text)
    if getattr(model, 'name', None) == 'cellpose3' and getattr(model, 'env', None):
        from ._segmentation_backends import _CELLPOSE3_MODELS, _worker_env

        name = str(getattr(model, 'model', ''))
        identity['environment'] = os.fspath(model.env)
        if name in _CELLPOSE3_MODELS:
            directory = _worker_env('cellpose3', model.env)['CELLPOSE_LOCAL_MODELS_PATH']
            basename = name if name == 'cyto3' else f'{name}torch_0'
            paths.extend([os.path.join(directory, basename),
                          os.path.join(directory, f'size_{basename}.npy')])
    cached = getattr(model, '_spacr_diameter_model_hashes', {})
    checkpoints = []
    for path in paths:
        try:
            stat = os.stat(path)
        except FileNotFoundError:
            checkpoints.append({'path': os.path.abspath(path), 'sha256': None})
            continue
        stamp = (stat.st_dev, stat.st_ino, stat.st_size,
                 stat.st_mtime_ns, stat.st_ctime_ns)
        previous = cached.get(path)
        digest = previous[1] if previous and previous[0] == stamp else sha256_file(path)
        cached[path] = (stamp, digest)
        checkpoints.append({'path': os.path.abspath(path), 'sha256': digest})
    try:
        model._spacr_diameter_model_hashes = cached
    except AttributeError:
        pass
    identity['checkpoints'] = checkpoints
    identity['options'] = getattr(model, 'options', {})
    key = ('pathogen_model' if object_type == 'pathogen'
           and settings.get('pathogen_model') is not None
           else f'{object_type}_model_name')
    if not checkpoints or any(record['sha256'] is None for record in checkpoints):
        identity['requested'] = settings.get(key)
        identity['metadata'] = (settings.get('model_metadata') or {}).get(
            'settings', {}).get(key)
    return {
        'mode': mode, 'model': identity,
        'backend': settings.get('segmentation_backend', 'cellpose'),
        'precision': settings.get('mask_inference_precision', 'auto'),
        'inference': {name: value for name, value in keywords.items()
                      if name not in {'batch_size', 'progress'}},
    }


def _diameter_bindings(model, images, settings, object_type, field_ids,
                       keywords, mode):
    """Resolve all field bindings before inference, preserving explicit None."""
    from .run_journal import (_resolved_parameter, _resolved_parameters,
                              _resolved_source)
    from .qt.i18n import tr

    if field_ids is None:
        return None
    if settings is None or not object_type or len(field_ids) != len(images):
        raise ValueError(tr("Diameter replay requires one field identity per model input and an object role."))
    _resolved_parameters(settings)
    configuration = _diameter_configuration(
        model, settings, object_type, keywords, mode)
    bindings = []
    for field_id, image in zip(field_ids, images):
        source = _resolved_source(image)
        found, value = _resolved_parameter(
            settings, field_id, f'diameter:{object_type}', source, configuration)
        bindings.append((field_id, source, configuration, found, value))
    return bindings


def _mask_replay(settings):
    """Keep requested spatial fields in a replay even when masks already exist."""
    from .run_journal import _resolved_parameters

    return _resolved_parameters(settings).replay


def _publish_diameter_parameters(settings):
    """Publish shared resolution records without replacing parent role settings."""
    from .run_journal import _publish_resolved_settings, _resolved_parameters
    from .settings import RESOLVED_PARAMETERS_KEY

    _publish_resolved_settings({RESOLVED_PARAMETERS_KEY: _resolved_parameters(settings)})


def _remember_diameter(settings, object_type, binding, value, model):
    """Record an exact model diameter without rounding or pooling fields."""
    from .run_journal import _record_resolved_parameter
    from .qt.i18n import tr

    if value is not None:
        if isinstance(value, bool) or not np.isfinite(value) or value < 0:
            raise ValueError(tr("The resolved diameter must be a finite nonnegative number or None."))
        value = float(value)
    field_id, source, configuration, found, _ = binding
    if not found:
        configuration = {**configuration, 'model': _diameter_configuration(
            model, settings, object_type, configuration['inference'],
            configuration['mode'])['model']}
    _record_resolved_parameter(settings, field_id, f'diameter:{object_type}',
                               source, configuration, value)


def _cellpose3_resolved_sizes(model, count):
    """Read one exact size-model result per image, or proven native checkpoints."""
    from .qt.i18n import tr

    values = list(getattr(model, 'estimated_diameters', None) or ())
    if len(values) == count and all(
            value is not None and np.isfinite(value) and value > 0
            for value in values):
        return values
    if (not values and (getattr(model, '_sized', None) is False
                        or os.path.isfile(str(getattr(model, 'model', ''))))):
        return [None] * count
    raise ValueError(tr("Cellpose 3 did not return one exact diameter per field. The run cannot be saved reproducibly."))


def _diameter_eval(model, images, *, settings, object_type, field_ids=None,
                   site, estimate=False, **keywords):
    """Evaluate spatial images with exact field diameters, retaining raw flows."""
    from .spacr_cellpose import parse_cellpose4_output

    bindings = _diameter_bindings(
        model, images, settings, object_type, field_ids, keywords,
        'cellpose3-size-model' if estimate else 'fixed-or-native')
    if bindings is None or not bindings:
        return _mask_eval(model, images, site=site, settings=settings, **keywords)
    if not any(binding[3] for binding in bindings):
        output = _mask_eval(model, images, site=site, settings=settings, **keywords)
        values = (_cellpose3_resolved_sizes(model, len(images)) if estimate
                  else [keywords.get('diameter')] * len(images))
        for binding, value in zip(bindings, values):
            _remember_diameter(settings, object_type, binding, value, model)
    elif not estimate and all(binding[3] and binding[4] == bindings[0][4]
                              for binding in bindings):
        output = _mask_eval(model, images, site=site, settings=settings,
                            **{**keywords, 'diameter': bindings[0][4]})
    else:
        masks, flows = [], []
        for image, binding in zip(images, bindings):
            diameter = binding[4] if binding[3] else keywords.get('diameter')
            result = _mask_eval(model, [image], site=site, settings=settings,
                                **{**keywords, 'diameter': diameter})
            if not binding[3]:
                value = (_cellpose3_resolved_sizes(model, 1)[0] if estimate
                         else diameter)
                _remember_diameter(settings, object_type, binding, value, model)
            parts = parse_cellpose4_output(result)
            masks.append(_first_mask(parts[0]))
            flows.append([values[0] for values in parts[1:]])
        output = (masks, flows, None)
    _publish_diameter_parameters(settings)
    return output


def _per_image_diameter_masks(model, images, eval_kwargs, fallback, *,
                              site='mask_sam', settings=None, field_ids=None,
                              object_type=''):
    """Segment each image at the object diameter Cellpose finds in it.

    Cellpose-SAM has no size model, so each image is first segmented at
    native scale (``diameter=None``) and the median object diameter of
    those masks is measured with :func:`cellpose.utils.diameters`, Cellpose's
    own measure (the diameter of the circle with the median object area).
    The image is then segmented again at that diameter. An image whose
    first pass finds no object is segmented at ``fallback``.

    :param model: a model with Cellpose's ``eval``.
    :param images: the ``(H, W, C)`` images of one batch.
    :param eval_kwargs: the keywords the batch would be segmented with.
    :param fallback: the diameter for an image with no first-pass object,
        or ``None`` for native scale.
    :param site: the governor's name for these calls, ``mask_shared_gpu``
        when the worker shares its GPU, as for the batch call.
    :param settings: run settings holding the governor keys, so a worker
        process honours the run's memory budget too.
    :param field_ids: optional stable field basenames for saved diameter replay.
    :param object_type: object role bound to those saved field diameters.
    :returns: ``(masks, flows, diameters)``, one entry per image.
    """
    from cellpose.utils import diameters as cellpose_diameters
    from .spacr_cellpose import parse_cellpose4_output

    keywords = {**eval_kwargs, 'batch_size': _explicit_tiles(settings) or 1}
    bindings = _diameter_bindings(
        model, images, settings, object_type, field_ids,
        {**keywords, 'diameter': fallback}, 'sam-per-image')
    masks, flows, used = [], [], []
    for index, image in enumerate(images):
        binding = bindings[index] if bindings is not None else None
        if binding is not None and binding[3]:
            diameter = binding[4]
        else:
            first = parse_cellpose4_output(_mask_eval(
                model, [image], site=site, settings=settings,
                **{**keywords, 'diameter': None}))[0]
            estimate = float(cellpose_diameters(_first_mask(first))[0])
            diameter = estimate if np.isfinite(estimate) and estimate > 0 else fallback
        found, found_flows = parse_cellpose4_output(_mask_eval(
            model, [image], site=site, settings=settings,
            **{**keywords, 'diameter': diameter}))[:2]
        masks.append(_first_mask(found))
        flows.append(found_flows[0])
        used.append(diameter)
        if binding is not None:
            _remember_diameter(settings, object_type, binding, diameter, model)
    if bindings is not None:
        _publish_diameter_parameters(settings)
    return masks, flows, used


def _note_the_diameter(settings, object_type, estimate=None):
    """Tell the run journal which diameter ``object_type`` was segmented with.

    :param settings: the run settings.
    :param object_type: the object.
    :param estimate: Cellpose's own estimate in pixels, when it gave one.
    """
    try:
        from .object_settings_table import _diameter_used_by
        from .run_journal import _record_diameter

        _record_diameter(object_type,
                         _diameter_used_by(settings, object_type, estimate),
                         estimate=estimate)
    except Exception as exc:
        from .qt.i18n import tr

        print(tr("The diameter for {object_type} was not recorded in the run "
                 "journal: {error}", object_type=object_type, error=str(exc)))


def _cellpose3_eval_settings(settings, object_type, default_diameter):
    """The legacy Cellpose 3 settings, as the keywords Cellpose 3 takes.

    Read here and nowhere else, so what Mask generation sends a Cellpose 3
    model is one function's answer. The object's own flow and cell
    probability thresholds are the ones used: they mean the same thing to
    both Cellposes.

    THE DIAMETER IS A NUMBER UNLESS THE SIZE MODEL IS ASKED FOR. A blank
    object diameter means native scale to Cellpose-SAM but "estimate it" to
    a named Cellpose 3 model, and the estimate is both slow and poor on
    Toxoplasma vacuoles: on plate1_A02_12 (item 507, 2026-09-25) cyto3 at
    diameter 44 took 11.9 s on the CPU and matched 24 of 33 objects, and at
    diameter 0 took 153 s and matched 7. So a blank diameter becomes the
    object's magnification default, and 0 is sent only when
    ``cellpose3_size_model`` is on or the user asked for it: a diameter of
    0 or "auto" is the size model estimating it (item 696).

    :param settings: the run's settings, defaults already filled.
    :param object_type: ``'cell'``, ``'nucleus'``, ``'pathogen'``, ...
    :param default_diameter: the object's magnification-derived diameter.
    :returns: ``(eval keywords, use the nucleus channel)``.
    :raises ValueError: for percentiles that are not ``0 <= low < high <=
        100``.
    """
    low = float(settings.get('cellpose3_percentile_low', 1.0))
    high = float(settings.get('cellpose3_percentile_high', 99.0))
    if not 0.0 <= low < high <= 100.0:
        raise ValueError(
            f"cellpose3_percentile_low={low} and cellpose3_percentile_high="
            f"{high} must satisfy 0 <= low < high <= 100")
    if (settings.get('cellpose3_size_model', False)
            or _estimates_per_image(settings, object_type)):
        diameter = 0.0
    else:
        diameter = _eval_diameter(settings.get(f'{object_type}_diameter'),
                                  object_type, default_diameter,
                                  estimates=True)
    keywords = dict(
        diameter=diameter,
        flow_threshold=settings.get(f'{object_type}_flow_threshold', 0.4),
        cellprob_threshold=settings.get(
            f'{object_type}_cellprob_threshold', 0.0),
        resample=bool(settings.get('cellpose3_resample', True)),
        augment=bool(settings.get('cellpose3_augment', False)),
        normalize={'normalize': True, 'percentile': [low, high]},
    )
    return keywords, bool(settings.get('cellpose3_add_nucleus_channel', True))


def _cellpose3_masks(model, images, settings, object_type, *, min_size,
                     default_diameter, batch_size=8, probabilities=False,
                     field_ids=None):
    """Segment a batch with a Cellpose 3 model; return what Cellpose-SAM does.

    Mask generation's own function for Cellpose 3 (item 503). What differs
    from Cellpose-SAM is decided here and only here:

    * INPUT SHAPE. Cellpose-SAM reads every channel it is given. Cellpose 3
      reads ``channels=[cyto, nucleus]``: a cell batch holds the cell plane
      then the nucleus plane, so each image is sent as ``(H, W, 2)`` -- the
      backend maps that to ``[1, 2]`` -- or, when ``cellpose3_add_nucleus_channel``
      is off or there is one plane, as the 2-D first plane with ``[0, 0]``.
    * SETTINGS. :func:`_cellpose3_eval_settings`: a real diameter, the
      object's thresholds, resample, augment, and percentile normalization.
    * OUTPUT SHAPE. Cellpose 3 answers per image with masks, flows, styles
      and diameters; the backend returns ``(masks, flows, None)`` and
      :func:`spacr.spacr_cellpose.parse_cellpose4_output` turns that into the
      per-image masks and flows the Cellpose-SAM path produces, so every
      line after this call -- merge/split/filter, tracking, the database,
      the saved ``.npy`` masks and Measure -- is the same code.

    :param model: what ``_load_backend('cellpose3', ...)`` returned; any
        Cellpose 3 name or weights file, see
        :func:`spacr._segmentation_backends._cellpose3_model`.
    :param images: ``(H, W, C)`` arrays as ``prepare_batch_for_segmentation``
        leaves them.
    :param settings: the run's settings.
    :param object_type: the object being segmented.
    :param min_size: smallest object Cellpose 3 keeps, in pixels.
    :param default_diameter: the object's magnification-derived diameter.
    :param batch_size: tiles per network pass.
    :param probabilities: also return each image's cell probability, for
        the Live preview's cell probability view.
    :param field_ids: optional stable field basenames for exact saved diameters.
    :returns: ``(masks, flows)``: one 2-D label image per input, and
        per-image flows in :func:`parse_cellpose4_output`'s layout; with
        ``probabilities``, ``(masks, flows, cell probabilities)``, one
        ``H x W`` array (or None) per image.
    """
    from .spacr_cellpose import parse_cellpose4_output

    keywords, use_nucleus = _cellpose3_eval_settings(
        settings, object_type, default_diameter)
    shaped = []
    for image in images:
        image = np.asarray(image)
        if image.ndim == 3 and image.shape[-1] >= 2 and use_nucleus:
            shaped.append(image[..., :2])
        elif image.ndim == 3:
            shaped.append(image[..., 0])
        else:
            shaped.append(image)
    output = _diameter_eval(model, shaped, site='mask_cellpose3', settings=settings,
                        object_type=object_type, field_ids=field_ids,
                        estimate=keywords['diameter'] == 0.0,
                        batch_size=int(batch_size), channel_axis=-1,
                        min_size=min_size, **keywords)
    estimated = list(getattr(model, 'estimated_diameters', None) or ())
    if keywords['diameter'] == 0.0 and estimated:
        _note_the_diameter({**settings, f'{object_type}_diameter': 'auto'},
                           object_type, float(np.median(estimated)))
    masks, flows, _, probability, _ = parse_cellpose4_output(output)
    if probabilities:
        return list(masks), flows, list(probability)
    return list(masks), flows


def _cellpose_dino_masks(model, images, settings, object_type, *, min_size,
                         default_diameter, batch_size=8,
                         probabilities=False, field_ids=None):
    """Segment a batch with a Cellpose-DINO model, as V1 does (item 525).

    The Cellpose-DINO backend answers the very ``eval`` call a Cellpose-SAM
    model takes, so this makes V1's Cellpose-SAM call and nothing else:
    ``normalize=False`` and ``channel_axis=-1`` on the prepared images,
    the object's own diameter (blank is the magnification default and 0 or
    "auto" lets the model keep its scale, as V1 sends them), its flow and
    cell probability thresholds, and
    ``resample`` as :func:`spacr.settings._get_object_settings` sets it --
    off for a pathogen, on for the rest. A 2-D image is given a channel
    axis of one, so the preview's single planes read as V1's images do.

    :param model: what ``_load_backend('cellpose_dino', ...)`` returned.
    :param images: ``(H, W, C)`` or ``(H, W)`` arrays.
    :param settings: the run's settings.
    :param object_type: the object being segmented.
    :param min_size: smallest object kept, in pixels.
    :param default_diameter: the object's magnification diameter, which a
        blank diameter segments at -- on this route as on V1's Cellpose-SAM
        call (item 696).
    :param batch_size: taken for the same reason and not used: the tile
        batch is V1's, :func:`_eval_tile_batch` of ``mask_eval_batch_size``
        (``'auto_vram'`` by default since dca15fa045, at most 8 off a CUDA
        card), so V1 and v2 make the same call.
    :param probabilities: also return each image's cell probability, for
        the Live preview's cell probability view.
    :returns: ``(masks, flows)``, or ``(masks, flows, cell probabilities)``
        with ``probabilities``, as :func:`_cellpose3_masks` returns them.
    """
    from .spacr_cellpose import parse_cellpose4_output

    shaped = []
    for image in images:
        image = np.asarray(image)
        shaped.append(image[..., np.newaxis] if image.ndim == 2 else image)
    output = _diameter_eval(
        model, shaped, site='mask_cellpose_dino', settings=settings,
        object_type=object_type, field_ids=field_ids,
        batch_size=_eval_tile_batch(settings, len(shaped)),
        normalize=False,
        channel_axis=-1,
        min_size=min_size,
        progress=True,
        diameter=_eval_diameter(settings.get(f'{object_type}_diameter'),
                                object_type, default_diameter),
        flow_threshold=settings.get(f'{object_type}_flow_threshold', 0.4),
        cellprob_threshold=settings.get(
            f'{object_type}_cellprob_threshold', 0.0),
        resample=object_type != 'pathogen')
    masks, flows, _, probability, _ = parse_cellpose4_output(output)
    if probabilities:
        return list(masks), flows, list(probability)
    return list(masks), flows


def _prefixed_masks(model, images, settings, object_type, *, min_size,
                    default_diameter, batch_size=8, probabilities=False,
                    field_ids=None):
    """Segment a batch with StarDist, InstanSeg or Omnipose (items 551-553).

    Each of those backends answers the ``eval`` call a Cellpose-SAM model
    takes and returns its shapes, so this is V1's Cellpose-SAM call, made
    exactly as :func:`_cellpose_dino_masks` makes it; what each model does
    with each setting is its worker's to say, and it names the settings it
    cannot honour.

    :param model: what ``_load_backend(<backend>, ...)`` returned.
    :returns: what :func:`_cellpose_dino_masks` returns.
    """
    return _cellpose_dino_masks(
        model, images, settings, object_type, min_size=min_size,
        default_diameter=default_diameter, batch_size=batch_size,
        probabilities=probabilities, field_ids=field_ids)


def _prefixed_model_route(model_name, settings=None):
    """Where a model setting that names its backend by prefix is segmented.

    One table for every caller -- Mask generation's ``pipeline_style``
    'v2', the Live preview and the Timelapse preview -- so a model value is
    read the same way everywhere. Each row is ``(backend, reads the prefix,
    masks function)``; the masks function takes :func:`_cellpose3_masks`'
    arguments and returns what it returns. ``cellpose3:`` goes to Cellpose
    3 (item 503), ``cellpose_dino:`` to Cellpose-DINO (item 525), and
    each backend whose spec has a prefix of its own -- ``stardist:`` and
    the rest (items 551-553) -- to that backend through
    :func:`_prefixed_masks`.

    A prefix wins over ``segmentation_backend``, as it does in V1: a
    ``cellpose_dino:`` object in a run whose backend is ``cellpose3`` is
    still segmented by Cellpose-DINO.

    :param model_name: an object's model setting, e.g. ``'cellpose3:cyto3'``.
    :param settings: the run's settings; ``segmentation_backend`` naming a
        row's backend routes there as well, as it does in V1.
    :returns: ``(backend name, masks function)``, or None for a model
        Cellpose-SAM segments.
    """
    from functools import partial

    from ._segmentation_backends import (_CELLPOSE3, _CELLPOSE_DINO,
                                         _cellpose3_choice,
                                         _cellpose_dino_choice,
                                         _prefixed_choice, _prefixed_names)

    backend = str((settings or {}).get('segmentation_backend')
                  or '').strip().lower()
    routes = ((_CELLPOSE3, _cellpose3_choice, _cellpose3_masks),
              (_CELLPOSE_DINO, _cellpose_dino_choice, _cellpose_dino_masks),
              *((name, partial(_prefixed_choice, name), _prefixed_masks)
                for name in _prefixed_names()))
    for name, choice, masks in routes:
        if choice(model_name) is not None:
            return name, masks
    for name, _choice, masks in routes:
        if backend == name:
            return name, masks
    return None


def _mask_at_field_size(mask, field_shape, object_type=""):
    """Return ``mask`` at its field's ``(height, width)``, labels unchanged.

    Every mask is saved at the size of the field it was segmented from, so
    the cell, nucleus and pathogen masks of one field line up pixel for
    pixel. A segmentation route that hands back labels at its working scale
    (Cellpose works at ``30 / diameter``, twice the field for a pathogen
    diameter of 15) is brought back here by nearest-neighbour sampling,
    which keeps every label an integer id and invents none.

    :param mask: a 2-D label image; anything else is returned untouched.
    :param field_shape: the field's ``(height, width)``, or ``None``.
    :param object_type: named in the note printed when a mask is resized.
    :returns: the mask, resized when its shape differed from the field's.
    """
    if field_shape is None or getattr(mask, "ndim", 0) != 2:
        return mask
    height, width = (int(field_shape[0]), int(field_shape[1]))
    if tuple(mask.shape) == (height, width):
        return mask
    rows = (np.arange(height) * mask.shape[0]) // height
    cols = (np.arange(width) * mask.shape[1]) // width
    print(f"{object_type} mask came back at {tuple(mask.shape)}; returned to "
          f"the field's {(height, width)}")
    return np.ascontiguousarray(mask[rows[:, None], cols[None, :]])


def _field_shape_of(batch):
    """``(height, width)`` of a channel-last batch of fields, or ``None``.

    :param batch: an ``(N, ..., Y, X, C)`` batch; the two axes before the
        channel axis are the field's height and width.
    """
    shape = getattr(batch, "shape", None)
    if shape is None or len(shape) < 4:
        return None
    return (int(shape[-3]), int(shape[-2]))


def merge_split_filter_masks(masks, intensity_images, settings, object_type, batch_filenames=None):
    """Merge by perimeter and filter each in-memory field's objects.

    Skips work when no operation is enabled for ``object_type``; otherwise
    processes each FOV serially so progress reporting stays in order.

    :param masks: 2D/3D ndarray or iterable of masks (one per field).
    :param intensity_images: Original own-channel arrays matching the masks,
        required only when an intensity bound is enabled. For channel-last
        batches the first channel must be the object's own channel.
    :param settings: Dict of pipeline settings; per-object-type suffixes control
        perimeter merging, min/max area, border removal and min/max intensity.
        Intensity bounds compare whole-object means in original image units;
        equality is retained and 0 disables each bound independently.
    :param object_type: Label used to look up per-object settings (``'cell'``,
        ``'nucleus'``, ``'pathogen'``, ``'organelle'``).
    :param batch_filenames: Optional per-FOV filenames used only for logging.
    :returns: Original ``masks`` unchanged when no operation is enabled, else a
        list of filtered mask arrays (one per FOV).
    """
    import numpy as np
    from .utils import (print_progress, _process_single_fov_in_memory,
                        _validated_intensity_bounds)

    pf = settings.get(f'{object_type}_perimeter_fraction', settings.get(f'{object_type}_perimiter_fraction', 0))
    mna = settings.get(f'{object_type}_min_area', 0)
    mxa = settings.get(f'{object_type}_max_area', 0)
    rb = settings.get(f'{object_type}_remove_border_objects', False)
    minimum, maximum = _validated_intensity_bounds(
        settings.get(f'{object_type}_min_intensity', 0),
        settings.get(f'{object_type}_max_intensity', 0))
    from .qt.mask_engine import settings_filters
    object_filters = settings_filters(settings, object_type)

    needs_work = (
        pf > 0 or mna > 0 or (mxa and mxa > 0) or rb or
        minimum > 0 or maximum > 0 or bool(object_filters)
    )

    if not needs_work:
        print(f"merge_split_filter_masks({object_type}): no operations needed, skipping")
        return masks

    if masks is None:
        return None

    print(f"merge_split_filter_masks({object_type}): "
          f"perimeter_merge={pf > 0}(frac={pf}), "
          f"min_area={mna}, max_area={mxa}, remove_border={rb}, "
          f"min_intensity={minimum}, max_intensity={maximum}, "
          f"object_filters={object_filters}")

    if isinstance(masks, np.ndarray):
        if masks.ndim == 2:
            mask_list = [masks]
        elif masks.ndim == 3:
            mask_list = [masks[i] for i in range(masks.shape[0])]
        else:
            raise ValueError(f"Unsupported masks ndim: {masks.ndim}")
    else:
        mask_list = list(masks)

    if intensity_images is None:
        intensity_list = [None] * len(mask_list)
    elif isinstance(intensity_images, np.ndarray):
        if intensity_images.ndim == 2:
            intensity_list = [intensity_images]
        elif intensity_images.ndim == 3:
            intensity_list = [intensity_images[i] for i in range(intensity_images.shape[0])]
        elif intensity_images.ndim == 4:
            intensity_list = [intensity_images[i] for i in range(intensity_images.shape[0])]
        else:
            raise ValueError(f"Unsupported intensity_images ndim: {intensity_images.ndim}")
    else:
        intensity_list = list(intensity_images)

    if len(mask_list) != len(intensity_list):
        raise ValueError(
            f"Number of masks ({len(mask_list)}) does not match number of intensity images ({len(intensity_list)})."
        )

    if batch_filenames is None:
        batch_filenames = [f'image_{i:06d}' for i in range(len(mask_list))]

    total = len(mask_list)
    time_ls = []

    def _progress(fov_idx, total_fovs, duration, op):
        """Record a per-FOV duration and emit the shared progress line."""
        time_ls.append(duration)
        print_progress(
            fov_idx + 1,
            total_fovs,
            n_jobs=1,
            time_ls=time_ls,
            batch_size=None,
            operation_type=op
        )

    def _run_one(idx, mask, intensity_img):
        """Run the configured filter pipeline against a single FOV mask."""
        out_mask = _process_single_fov_in_memory(
            mask=mask,
            intensity_img=intensity_img,
            intensity_channel=0,
            do_perimeter_merge=(pf > 0),
            perimeter_fraction=pf,
            min_area=mna,
            max_area=mxa if mxa else 0,
            remove_border_objects=rb,
            min_intensity=minimum,
            max_intensity=maximum,
            filters=object_filters,
            progress_callback=_progress,
            fov_index=idx,
            total_fovs=total,
            op_name=f'merge_{object_type}',
        )
        return out_mask

    filtered_masks = [
        _run_one(idx, mask, img)
        for idx, (mask, img) in enumerate(zip(mask_list, intensity_list))
    ]

    return filtered_masks

def _run_seg_qc(src, settings, object_type, *, mask_folder=None):
    """Score the masks just written and surface the segmentation scorecard.

    Called at the end of every mask generator, once per object type, while the
    masks are the newest thing on disk and before anyone spends hours in
    ``measure_crop`` on them. Controlled by the ``seg_qc`` setting:

    * ``'off'`` — return immediately, touch nothing.
    * ``'report'`` (default) — score every field, write
      ``<plate>/qc/segmentation_qc_<object_type>.csv`` and print the card.
      Nothing is filtered, skipped or deleted; the point is that the user sees
      a bad plate now instead of discovering it in the measurements.
    * ``'flag'`` — as ``'report'``, plus a ``..._flags.json`` sidecar and the
      per-field flags recorded in ``settings['seg_qc_flags'][object_type]`` for
      a downstream step to act on.

    :param src: the mask source folder the generator was given (the one holding
        the ``.npz`` batches and the ``<object_type>_mask_stack`` output).
    :param settings: pipeline settings; read for ``seg_qc``, the ``seg_qc_*``
        thresholds and ``verbose``. Mutated only in ``'flag'`` mode.
    :param object_type: which masks to score.
    :param mask_folder: optional finalized-mask directory to score instead of
        the raw mask stack. Report destination and object identity stay tied
        to ``src`` and ``object_type``.
    :returns: the dict :func:`spacr.seg_qc.run_segmentation_qc` returns, or
        None when QC is off, unavailable or it failed.
    """
    try:
        from .seg_qc import (SegmentationQCFailed, qc_mode,
                             run_segmentation_qc, thresholds_from_settings)
    except Exception as exc:
        print(f"Segmentation QC skipped for {object_type}: {type(exc).__name__}: {exc}")
        return None

    try:
        mode = qc_mode(settings)
        if mode == 'off':
            return None

        if mask_folder is None:
            mask_folder = os.path.join(src, f'{object_type}_mask_stack')
        dst = _layout_project(src) or src
        result = run_segmentation_qc(
            mask_folder,
            object_type=object_type,
            dst=dst,
            mode=mode,
            thresholds=thresholds_from_settings(settings),
            verbose=bool(settings.get('verbose', True)),
        )
    except SegmentationQCFailed:
        raise
    except Exception as exc:
        print(f"Segmentation QC skipped for {object_type}: {type(exc).__name__}: {exc}")
        return None

    if result is not None and result.get('mode') == 'flag':
        settings.setdefault('seg_qc_flags', {})[object_type] = result['flags']
    return result


def _robustness_sample(src, settings, object_type):
    """The fields the robustness report re-segments, cut from the ``.npz`` batches.

    ``robustness_fields`` fields are drawn at random (seeded by
    ``random_seed``) from every batch under ``src``, keeping the channels
    ``object_type`` is segmented from, scaled to 0..1 as the generator scales
    them, and centre-cropped to ``robustness_crop`` pixels a side when that is
    set, so the grid stays fast.

    :returns: ``(name, image)`` pairs, ``image`` ``(Y, X, C)`` float32.
    """
    from .utils import _get_cellpose_channels, prepare_batch_for_segmentation

    _fill_cellpose_channel_positions(settings)
    _, cellpose_channels = _get_cellpose_channels(settings)
    channels = cellpose_channels.get(object_type, [])
    if not channels:
        return []
    from ._mask_batches import _batch_paths as _planned_batch_paths

    paths = sorted(_planned_batch_paths(src, os.listdir))
    rng = np.random.default_rng(int(settings.get('random_seed') or 0))
    wanted = max(1, int(settings.get('robustness_fields') or 4))
    crop = int(settings.get('robustness_crop') or 0)
    chosen = []
    for path in rng.permutation(paths) if paths else []:
        with open_mask_batch(path, settings=settings) as data:
            stack, names = data['data'], data['filenames']
            for index in rng.permutation(len(stack)):
                if len(chosen) >= wanted:
                    break
                field = stack[index]
                if field.ndim != 3:
                    continue
                field = field[..., [0]] if field.shape[-1] == 1 else field[..., channels]
                if crop > 0:
                    y0 = max(0, (field.shape[0] - crop) // 2)
                    x0 = max(0, (field.shape[1] - crop) // 2)
                    field = field[y0:y0 + crop, x0:x0 + crop]
                image = prepare_batch_for_segmentation(np.array(field[None]))[0]
                chosen.append((str(names[index]), image))
        if len(chosen) >= wanted:
            break
    return chosen


def _pinned_object_model(settings, object_type, model_name, backend):
    """Resolve a role's recorded bytes only at actual model construction."""
    from .model_zoo import _resolve_pinned_model_file

    key = ('pathogen_model' if object_type == 'pathogen'
           and settings.get('pathogen_model') is not None else f'{object_type}_model_name')
    resolved = _resolve_pinned_model_file(settings, key, kinds=(backend,))
    return str(resolved) if resolved is not None else model_name


def _robustness_segmenter(settings, object_type):
    """A ``segment(image, point)`` that runs the run's Cellpose model at one grid point.

    Loads the model the generator would load for ``object_type`` (stock
    Cellpose-SAM or the checkpoint its model setting names) once, and calls
    it as the generator does, with the grid point's diameter, thresholds and,
    when ``point['enhance']``, CLAHE applied to each channel first.

    :raises ValueError: for a model served by another backend, whose
        environment the report does not start.
    """
    from .settings import _get_object_settings
    from ._segmentation_backends import (_backend_name, _cellpose3_choice,
                                         _cellpose_dino_choice, _prefixed_backend)

    object_settings = _get_object_settings(object_type, settings)
    model_name = object_settings['model_name']
    if object_type == 'pathogen' and settings.get('pathogen_model') is not None:
        model_name = settings['pathogen_model']
    if (_backend_name(settings.get('segmentation_backend', 'cellpose')) != 'cellpose'
            or _cellpose3_choice(model_name) is not None
            or _cellpose_dino_choice(model_name) is not None
            or _prefixed_backend(model_name) is not None):
        raise ValueError(f"the robustness report runs Cellpose-SAM models only, "
                         f"not {model_name!r}")
    model_name = _pinned_object_model(settings, object_type, model_name, 'cellpose')
    model_key = ('pathogen_model' if object_type == 'pathogen'
                 and settings.get('pathogen_model') is not None else f'{object_type}_model_name')
    from .utils import build_cellpose_model

    model = build_cellpose_model(model_name, settings=settings, object_type=object_type,
                                 setting=model_key, factory=cp_models.CellposeModel)
    return partial(_robustness_segment, model, object_settings, object_type)


def _robustness_segment(model, object_settings, object_type, image, point):
    """Segment one field at one robustness grid point with a loaded Cellpose model.

    With ``point['enhance']`` each channel is contrast-enhanced (CLAHE)
    first; the diameter and thresholds are the grid point's.

    :returns: the label mask.
    """
    from .qt.detect_chain import Chain, prepare
    from .spacr_cellpose import parse_cellpose4_output

    if point.get('enhance'):
        clahe = Chain(clahe=True)
        image = np.stack([prepare(image[..., c], clahe) for c in range(image.shape[-1])],
                         axis=-1).astype(np.float32)
    output = _mask_eval(
        model, [image], site='mask_robustness', batch_size=1, normalize=False,
        channel_axis=-1, min_size=object_settings['min_size'], progress=False,
        diameter=_eval_diameter(point.get('diameter'), object_type),
        flow_threshold=point['flow_threshold'],
        cellprob_threshold=point['cellprob_threshold'],
        resample=object_settings['resample'])
    return np.asarray(parse_cellpose4_output(output)[0][0])


def _run_robustness_report(src, settings, object_type, *, segment=None):
    """Re-segment a sample of fields over a small parameter grid and report how stable the results are.

    Runs only with ``robustness_report`` on. A few fields
    (:func:`_robustness_sample`) are segmented again at the run's own
    settings and with the diameter, the flow and cell-probability thresholds
    and contrast enhancement each moved alone
    (:func:`spacr.seg_qc._robustness_grid`); object count, median area, mean
    object intensity and the fraction of the run's objects found again are
    compared, and a grid point whose median change exceeds
    ``robustness_tolerance`` is flagged fragile. Writes
    ``<plate>/qc/segmentation_robustness_<object_type>.csv`` (one row per
    grid point), ``..._fields.csv`` (one row per field and grid point) and a
    heatmap, and prints the summary. Two-dimensional fields only.

    :param src: the ``masks`` folder holding the ``.npz`` batches or the ``batch_plan.json`` they are built from.
    :param settings: the mask-generation settings.
    :param object_type: the object whose segmentation is tested.
    :param segment: ``segment(image, point)`` -> labels, instead of the run's
        Cellpose model.
    :returns: the per-grid-point summary DataFrame, or None when the report is
        off, has nothing to sample or failed. Never raises into the run.
    """
    if not settings.get('robustness_report'):
        return None
    try:
        from .seg_qc import (CARD_DIR, _format_robustness, _robustness_figure,
                             _robustness_grid, _score_robustness)
        from .plot import save_figure
        from .tabular import write_table

        if _z_stack_plan(settings) is not None or _t_stack_plan(settings) is not None:
            print(f"Segmentation robustness skipped for {object_type}: "
                  f"it re-segments two-dimensional fields only.")
            return None
        fields = _robustness_sample(src, settings, object_type)
        if not fields:
            print(f"Segmentation robustness found no {object_type} fields to sample in {src}.")
            return None
        tolerance = float(settings.get('robustness_tolerance') or 0.2)
        grid = _robustness_grid(settings, object_type)
        if segment is None:
            segment = _robustness_segmenter(settings, object_type)
        per_field, summary = _score_robustness(fields, segment, grid, tolerance)
        out_dir = os.path.join(os.path.dirname(os.fspath(src)) or os.fspath(src), CARD_DIR)
        stem = os.path.join(out_dir, f'segmentation_robustness_{object_type}')
        write_table(summary, stem + '.csv')
        write_table(per_field, stem + '_fields.csv')
        save_figure(_robustness_figure(summary, tolerance, object_type), stem + '.pdf',
                    close=True)
        print(_format_robustness(summary, object_type, tolerance))
        print(f"Segmentation robustness written to {stem}.csv")
        return summary
    except Exception as exc:
        print(f"Segmentation robustness skipped for {object_type}: {type(exc).__name__}: {exc}")
        return None



def _z_stack_plan(settings):
    """Return the :class:`spacr.zstack.ZStackSpec` for this run, or None.

    :param settings: pipeline settings dict.
    :returns: a spec when ``z_stack`` is on, else ``None``.
    """
    from .zstack import plan_from_settings

    return plan_from_settings(settings)


def _require_z_axis(stack, z_plan, path):
    """Stop the run when 3D is on but the array that arrived is flat.

    The alternative -- quietly segmenting the projection and calling the
    result 3-D -- is the failure mode this whole feature exists to avoid, so
    it is a hard error naming both the cause and the way out.

    :param stack: the ``(N, ...)`` array loaded from one ``.npz`` batch.
    :param z_plan: the active spec.
    :param path: the ``.npz`` path, for the message.
    :raises spacr.zstack.ZAxisNotPresentError: when there is no z axis.
    """
    from .zstack import ZAxisNotPresentError

    if stack.ndim >= 5:
        return

    raise ZAxisNotPresentError(
        f"z_stack is on but {os.path.basename(path)} holds an array of shape "
        f"{stack.shape}, which is (fields, Y, X, channels) -- there is no z "
        f"axis left to segment. spaCR's image ingest "
        f"(io._rename_and_organize_image_files) collapses every z plane of a "
        f"field into one plane while organising the raw files, so by the time "
        f"a batch reaches segmentation the z axis is already gone. Either turn "
        f"z_stack off and accept the projection spaCR has always made, or hand "
        f"spacr.zstack.segment_3d your (Z, Y, X, C) volumes directly through "
        f"the Python API. spaCR will not segment the projection and report it "
        f"as a 3-D result."
    )


def _cellpose_z_segment_fn(model, eval_kwargs, stitch_threshold):
    """Adapt ``CellposeModel.eval`` to the ``segment_fn`` contract of zstack.

    ``spacr.zstack`` knows nothing about Cellpose; it calls
    ``segment_fn(array, **kwargs)`` and this closure maps those kwargs onto
    ``eval``. Two of them are worth stating because Cellpose 4 is quiet about
    them:

    * ``do_3D=True`` is the only setting under which Cellpose honours
      ``anisotropy`` at all. With ``do_3D=False`` it accepts the argument and
      ignores it silently, which is why the stitch branch here never passes
      it.
    * Rather than let Cellpose stitch (``stitch_threshold`` in ``eval``), the
      stitch branch asks it for plain per-plane 2-D masks and links them with
      :func:`spacr.zstack.stitch_planes`. ``cellpose.utils.stitch3D`` resets
      its label counter after an empty plane, so an ``[objects][empty]
      [objects]`` stack there reuses ids and silently fuses unrelated objects;
      ours draws every new label from one monotonic counter.

    :param model: a loaded ``CellposeModel``.
    :param eval_kwargs: kwargs shared with the 2-D path.
    :param stitch_threshold: kept for the caller's records; the linking itself
        happens in :func:`spacr.zstack.stitch_planes`.
    :returns: a callable matching the ``segment_fn`` contract.
    """
    def _segment(array, do_3D=False, anisotropy=None, z_axis=None, stitch=False):
        """Return labels from a 3-D, plane-list, or single-plane Cellpose call."""
        kwargs = dict(eval_kwargs)

        if do_3D:
            kwargs.update(
                do_3D=True,
                anisotropy=anisotropy,
                z_axis=0 if z_axis is None else int(z_axis),
                channel_axis=-1,
            )
            output = _mask_eval(model, array, site='mask_z', **kwargs)
            return np.asarray(output[0])

        if stitch:
            planes = [array[z] for z in range(array.shape[0])]
            kwargs['batch_size'] = len(planes)
            output = _mask_eval(model, planes, site='mask_z', **kwargs)
            return np.asarray(output[0])

        output = _mask_eval(model, [array], site='mask_z', **kwargs)
        return np.asarray(output[0][0])

    return _segment


def _segment_volumes_with_z(volumes, model, z_plan, eval_kwargs):
    """Segment one field at a time under the active z plan.

    Deliberately a plain loop rather than a batched call: a z-stack is ``n_z``
    times a field, so a batch of them is ``batch_size * n_z`` fields in memory
    at once. See :func:`spacr.zstack.estimate_peak_bytes` for the per-field
    footprint.

    :param volumes: sequence of ``(Z, Y, X, C)`` arrays, one per field.
    :param model: a loaded ``CellposeModel``.
    :param z_plan: the active :class:`spacr.zstack.ZStackSpec`.
    :param eval_kwargs: kwargs shared with the 2-D path.
    :returns: ``(masks, results, intensity)`` — a list of label arrays, 2-D
        under ``'project'`` and 3-D otherwise; the matching
        :class:`spacr.zstack.ZStackResult` records; and, under ``'project'``
        only, the projected ``(N, Y, X, C)`` normalized model-input array.
        These values are not raw intensity-filter units; absolute bounds use
        original own-channel planes loaded separately by
        :func:`_raw_filter_images`.
    """
    from .zstack import project, segment_3d

    z_axis = 0 if z_plan.z_axis is None else z_plan.z_axis
    segment_fn = _cellpose_z_segment_fn(
        model, eval_kwargs, z_plan.stitch_threshold
    )

    masks, results = [], []
    for volume in volumes:
        result = segment_3d(
            volume,
            segment_fn=segment_fn,
            mode=z_plan.mode,
            stitch_threshold=z_plan.stitch_threshold,
            anisotropy=z_plan.anisotropy,
            voxel_size_um=z_plan.voxel_size_um,
            projection=z_plan.projection,
            z_axis=z_axis,
            resample_to_isotropic=z_plan.resample_to_isotropic,
        )
        masks.append(result.labels)
        results.append(result)

    intensity = None
    if z_plan.mode == 'project' and volumes:
        intensity = np.stack([
            project(volume, mode=z_plan.projection, z_axis=z_axis)
            for volume in volumes
        ])

    return masks, results, intensity




def _t_stack_plan(settings):
    """Return the :class:`spacr.zstack.TStackSpec` for this run, or None.

    The t counterpart of :func:`_z_stack_plan`, and deliberately the same
    shape: one delegation to the settings bridge in :mod:`spacr.zstack`, which
    returns ``None`` whenever ``t_stack`` is off so that every caller can
    branch on a single value.

    :param settings: pipeline settings dict.
    :returns: a spec when ``t_stack`` is on, else ``None``.
    :raises spacr.zstack.AmbiguousAxisOrderError: when ``t_stack`` is on but
        neither ``t_axis_order`` nor ``t_axis``/``z_axis`` says which leading
        axis is time.
    :raises spacr.zstack.TStackError: when the 4D settings are otherwise
        self-inconsistent.
    """
    from .zstack import plan_4d_from_settings

    return plan_4d_from_settings(settings)


def _reconcile_z_and_t_plans(z_plan, t_plan, timelapse=False):
    """Decide which of the two Beta plans actually drives this run.

    ``t_stack`` and ``z_stack`` are not independent: ``zstack.segment_4d``
    calls ``zstack.segment_3d`` once per timepoint, with the z settings read
    from the very same keys ``zstack.plan_from_settings`` reads. So when both
    are on the 4-D plan already *is* the 3-D plan, applied per timepoint, and
    leaving the 3-D plan live as well would segment every field twice and keep
    only the second answer. The 4-D plan therefore supersedes it, out loud.

    :param z_plan: the :class:`spacr.zstack.ZStackSpec`, or ``None``.
    :param t_plan: the :class:`spacr.zstack.TStackSpec`, or ``None``.
    :param timelapse: whether the legacy 2-D ``timelapse`` tracking is also on.
    :returns: the z plan to keep -- ``z_plan`` unchanged when ``t_plan`` is
        ``None``, and ``None`` once the 4-D plan has taken over.
    :raises spacr.zstack.TrackerIsTwoDError: when ``timelapse`` tracking is on
        and the 4-D plan produces volumes its adapters cannot link.
    """
    from .zstack import TrackerIsTwoDError

    if t_plan is None:
        return z_plan

    if z_plan is not None:
        print(
            f"z_stack and t_stack are both on: the 4-D plan supersedes the "
            f"3-D one. zstack.segment_4d runs zstack.segment_3d once per "
            f"timepoint with these very same z settings "
            f"(z_segmentation_mode='{t_plan.z_mode}', "
            f"z_projection='{t_plan.projection}'), so keeping both live would "
            f"segment every field twice and discard the first answer."
        )

    if timelapse and t_plan.z_axis is not None and t_plan.z_mode != 'project':
        raise TrackerIsTwoDError(
            f"t_stack is on with z_segmentation_mode='{t_plan.z_mode}', which "
            f"produces (Z, Y, X) label volumes, but the `timelapse` setting is "
            f"on too and every one of spaCR's timelapse tracking adapters "
            f"(spacr.timelapse._btrack_track_cells, _trackpy_track_cells, "
            f"_trackastra_track_cells, _ultrack_track_cells) requires a flat "
            f"(T, Y, X) stack and raises on anything else. Either set "
            f"z_segmentation_mode='project' so the masks stay 2-D, or turn "
            f"`timelapse` off and link the volumes yourself with "
            f"zstack.track_4d, which does track in 3-D. spaCR will not "
            f"project the volumes away to make the 2-D tracker accept them."
        )

    return None


def _require_t_axis(stack, t_plan, path):
    """Stop the run when 4D is on but the array that arrived is not 4-D.

    The exact counterpart of :func:`_require_z_axis`, and it exists for the
    same reason: quietly segmenting one projected plane per timepoint and
    calling the result 4-D is indistinguishable, after the fact, from a real
    4-D run. So it is a hard error naming both the cause and the way out.

    ``t_stack`` reads time and z from the declared acquisition axes. What is
    missing from an ordinary batch is the **z** axis: ``(N, Y, X, C)`` has
    four axes where a 4-D acquisition needs five.

    A spec with ``z_axis=None`` describes a flat ``(T, Y, X, C)`` time series
    and needs only four, which is what an ordinary batch already is -- see
    :func:`spacr.zstack.segment_4d`, which makes one plain 2-D call per frame
    for it. ``t_axis_order='TYX'`` declares that flat case explicitly; the
    legacy ``timelapse`` setting also supports flat time series without a
    t-stack plan.

    :param stack: the ``(N, ...)`` array loaded from one ``.npz`` batch.
    :param t_plan: the active :class:`spacr.zstack.TStackSpec`.
    :param path: the ``.npz`` path, for the message.
    :raises spacr.zstack.TAxisNotPresentError: when there is no 4-D array here.
    """
    from .zstack import TAxisNotPresentError

    if stack.ndim >= (4 if t_plan.z_axis is None else 5):
        return

    raise TAxisNotPresentError(
        f"t_stack is on but {os.path.basename(path)} holds an array of shape "
        f"{stack.shape}, which is (timepoints, Y, X, channels) -- there is a "
        f"time axis but no z axis, so this is a flat 2-D time series and not "
        f"the (T, Z, Y, X, C) acquisition t_stack describes "
        f"(t_axis={t_plan.t_axis}, z_axis={t_plan.z_axis}). spaCR's image "
        f"ingest (io._rename_and_organize_image_files) collapses every z plane "
        f"of a field into one plane while organising the raw files, so by the "
        f"time a batch reaches segmentation the z axis is already gone. Turn "
        f"t_stack off: for a flat 2-D time series the `timelapse` setting is "
        f"the path that works today and it is untouched by any of this. To "
        f"segment real volumes over time, hand spacr.zstack.segment_4d your "
        f"(T, Z, Y, X, C) arrays directly through the Python API. spaCR will "
        f"not segment the projection and report it as a 4-D result."
    )


def _segment_timepoints_with_t(acquisition, model, t_plan, eval_kwargs):
    """Segment one ``(T, Z, Y, X, C)`` acquisition under the active t plan.

    The adapter is :func:`_cellpose_z_segment_fn`, unchanged: ``segment_4d``
    hands each timepoint to ``segment_3d``, which calls ``segment_fn`` with
    exactly the kwargs the 3-D path already documents. There is deliberately
    no second Cellpose adapter -- a 4-D run and a 3-D run must not be able to
    drift apart in how they drive the model.

    :param acquisition: a ``(T, Z, Y, X, C)`` array, axes as ``t_plan`` names
        them.
    :param model: a loaded ``CellposeModel``.
    :param t_plan: the active :class:`spacr.zstack.TStackSpec`.
    :param eval_kwargs: kwargs shared with the 2-D path.
    :returns: ``(masks, result, intensity)`` — one label array per timepoint,
        2-D under ``'project'`` and 3-D otherwise; the
        :class:`spacr.zstack.TStackResult`; and, under ``'project'`` only, the
        projected ``(T, Y, X, C)`` normalized model-input array. These values
        are not raw intensity-filter units; absolute bounds use original
        own-channel planes loaded separately by :func:`_raw_filter_images`.
    """
    from .zstack import iter_volumes, project, segment_4d

    segment_fn = _cellpose_z_segment_fn(
        model, eval_kwargs, t_plan.stitch_threshold
    )

    result = segment_4d(acquisition, t_plan, segment_fn=segment_fn)
    masks = [np.asarray(frame) for frame in np.asarray(result.labels)]

    intensity = None
    if t_plan.z_axis is None:
        pass
    elif t_plan.z_mode == 'project':
        intensity = np.stack([
            project(volume, mode=t_plan.projection, z_axis=0)
            for volume in iter_volumes(acquisition, t_plan)
        ])

    return masks, result, intensity


def _refuse_t_stack(settings, where):
    """Stop a generator that cannot honour ``t_stack`` from silently ignoring it.

    Only :func:`generate_cellpose_masks_sam` implements the 4-D path. The other
    generators would segment each field independently in 2-D and return exactly
    what a run with ``t_stack`` off returns, while the settings panel said 4-D
    — which is the failure this whole feature exists to prevent, so they say so
    instead.

    :param settings: pipeline settings dict.
    :param where: the generator's name, for the message.
    :raises spacr.zstack.TStackError: when ``t_stack`` is on.
    """
    if not settings.get('t_stack', False):
        return

    from .zstack import TStackError

    raise TStackError(
        f"t_stack is on but {where} does not implement the 4-D path: it "
        f"segments every field independently in 2-D and would hand back "
        f"exactly the masks a run with t_stack off produces, while the "
        f"settings said 4-D. Only object.generate_cellpose_masks_sam reads "
        f"t_stack today. Either run that generator, or turn t_stack off. "
        f"spaCR will not accept a 4-D setting and quietly return a 2-D result."
    )


def _raw_filter_images(src, filenames, model_inputs, masks, channel, *,
                       z_axis=None, projection=None):
    """Read original own-channel values on the canvas the model segmented.

    Filenames are the surviving resume manifest, while the canvas comes
    from the retained normalized batch, not the size of surviving fields.
    Projected volumes reuse the model's projection, including its focus
    plane choice. Whole-volume labels keep the complete original z axis.
    """
    from .zstack import _best_focus_index, project

    if not (len(filenames) == len(model_inputs) == len(masks)):
        raise ValueError("Raw intensity fields, model inputs and masks must align")
    if channel is None:
        raise ValueError("Intensity filtering requires an explicit own-channel index")
    result = []
    for filename, model_input, mask in zip(filenames, model_inputs, masks):
        filename = str(filename)
        if os.path.basename(filename) != filename:
            raise ValueError("Raw intensity filenames must be field basenames")
        raw = np.load(os.path.join(_layout_dir(_layout_project(src), 'stack'), filename))
        canvas = np.shape(model_input)[:-1]
        if raw.ndim == len(canvas) and int(channel) == 0:
            plane = raw
        elif raw.ndim == len(canvas) + 1 and 0 <= int(channel) < raw.shape[-1]:
            plane = raw[..., int(channel)]
        else:
            raise ValueError(f"Raw intensity shape/channel mismatch for {filename}")
        if any(actual > target for actual, target in zip(plane.shape, canvas)):
            raise ValueError(f"Raw intensity field exceeds segmentation canvas: {filename}")
        plane = np.pad(plane, [(0, target - actual)
                              for actual, target in zip(plane.shape, canvas)])
        if z_axis is not None:
            plane = np.moveaxis(plane, z_axis, 0)
            if np.ndim(mask) == plane.ndim - 1:
                if plane.shape[0] == 1:
                    plane = plane[0]
                elif projection == 'best_focus':
                    selected = np.moveaxis(model_input, z_axis, 0)
                    plane = plane[_best_focus_index(selected)]
                else:
                    plane = project(plane, mode=projection, z_axis=0)
        if plane.shape != np.shape(mask):
            raise ValueError(f"Raw intensity plane must have the same shape as mask: {filename}")
        result.append(plane)
    return result


def _fill_cellpose_channel_positions(settings):
    """Recompute derived archive positions from the current raw-channel settings."""
    from .utils import MASK_CHANNEL_ROLE_ORDER, dense_mask_channel_positions

    dense = dense_mask_channel_positions(settings)
    for key in MASK_CHANNEL_ROLE_ORDER:
        derived = f'cellpose_{key}'
        raw = settings.get(key)
        try:
            position = dense[int(raw)] if raw is not None else None
        except (TypeError, ValueError, KeyError):
            position = None
        if position is None:
            settings.pop(derived, None)
        else:
            settings[derived] = position
    return settings


def _assigned_mask_archives(src, batch_paths):
    """Validate an explicit worker assignment without changing output roots."""
    if isinstance(batch_paths, (str, bytes, os.PathLike)):
        raise ValueError('batch_paths must be a sequence of NPZ paths')
    root = os.path.realpath(os.fspath(src))
    selected = []
    for value in batch_paths:
        path = os.fspath(value)
        if not os.path.isabs(path):
            path = os.path.join(root, path)
        path = os.path.abspath(path)
        from ._mask_batches import _batch_index_of as batch_index_of, _read_plan as read_plan

        planned = False
        if not os.path.isfile(path) and batch_index_of(path) is not None:
            plan = read_plan(root)
            planned = plan is not None and 0 <= batch_index_of(path) < len(plan['batches'])
        if (os.path.realpath(os.path.dirname(path)) != root
                or os.path.basename(path).startswith('.')
                or not path.endswith('.npz') or not (os.path.isfile(path) or planned)):
            raise ValueError(f'Mask batch is not a prepared NPZ under {root}: {path}')
        if path in selected:
            raise ValueError(f'Mask batch assigned more than once: {path}')
        selected.append(path)
    return selected


def _eval_tile_batch(settings, field_count):
    """The tile batch Cellpose's network runs at, from ``mask_eval_batch_size``.

    ``'auto_vram'`` reads the calibrated tile count from the shared plan,
    or the CPU rule when no CUDA model is available. ``0`` retains one tile
    per field in the batch. A positive number explicitly selects the tiles
    passed through the network at once.

    :param settings: run settings.
    :param field_count: fields in the batch.
    :returns: the ``batch_size`` handed to Cellpose's ``eval``.
    :raises ValueError: when the setting is negative or not a whole number.
    """
    from ._mask_batches import _resolved_tiles, _wants_auto_tiles

    if _wants_auto_tiles(settings):
        return _resolved_tiles(settings, field_count)
    value = (settings or {}).get('mask_eval_batch_size', 0)
    if value in (None, ''):
        return field_count
    try:
        tiles = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"mask_eval_batch_size must be a whole number of tiles, got {value!r}")
    if tiles < 0:
        raise ValueError(f"mask_eval_batch_size must be 0 or more, got {tiles}")
    return tiles or field_count


def _explicit_tiles(settings):
    """The tile batch ``mask_eval_batch_size`` fixes, or 0 when it is automatic.

    A positive number is explicit: every mask call runs at exactly that
    batch. ``'auto_vram'`` and ``0`` (one tile per resident field) leave the
    choice to spaCR, and a number filled in as the default of an older
    settings file is not the user's (:func:`spacr._mask_batches._tiles_set_by_user`).

    :param settings: run settings.
    :returns: the number of tiles, or 0.
    """
    from ._mask_batches import _tiles_set_by_user, _wants_auto_tiles

    if _wants_auto_tiles(settings):
        return 0
    tiles = _eval_tile_batch(settings, 0)
    return tiles if tiles and _tiles_set_by_user(settings, 'mask_eval_batch_size') else 0


def _with_inference_precision(model_kwargs, settings):
    """Apply ``mask_inference_precision`` to the Cellpose model keyword arguments.

    ``auto`` leaves them as the accelerator chose (bfloat16 weights on a CUDA
    GPU, float32 elsewhere); ``bf16`` and ``fp32`` force the weights' format.

    :param model_kwargs: from ``accelerator.cellpose_kwargs()``.
    :param settings: run settings.
    :returns: a new dict.
    :raises ValueError: for any other value.
    """
    from .accelerator import apply_precision

    return apply_precision(model_kwargs, settings)


def _mask_eval(model, x, *, site, settings=None, exact=None, **kwargs):
    """Call ``model.eval(x, **kwargs)`` under the GPU memory governor.

    A model that runs in this process (Cellpose-SAM and the in-process
    backends) is governed: on a shared card a batch that would not fit is
    shrunk, retried at half size after an out-of-memory error or moved to the
    CPU, instead of stopping the run. A tile batch that a setting fixes is
    never changed: the call waits for memory and then stops the run. With
    memory to spare, or without a CUDA device, the call is made exactly as
    asked, so the masks are the same.
    A model with no device of its own, such as a backend served from its
    own environment, is called directly.

    :param model: a model with Cellpose's ``eval``.
    :param x: the image or images.
    :param site: the governor's name for this call site.
    :param settings: run settings holding the governor keys, if any, and
        ``gpu_deterministic`` (item 1047), which switches torch to
        deterministic algorithms and turns a refusal into a
        :class:`spacr.gpu_determinism.GpuDeterminismError`.
    :param exact: the setting that fixes ``batch_size``, or False for a batch
        that may change. None names ``mask_eval_batch_size`` when that
        setting holds this number.
    :param kwargs: passed to ``eval``; ``batch_size`` is the size asked for.
        Supported flat CUDA batches (Cellpose releases in
        ``_mask_tracing._SPLIT_VERIFIED``) overlap public tracing on
        an independent stream within the same resident batch.
    :returns: what ``eval`` returned.
    """
    from ._gpu_governor import _governed_eval, _model_device, _note_tile_batch
    from .gpu_determinism import apply_gpu_deterministic, explain_nondeterministic

    deterministic = apply_gpu_deterministic(settings)
    asked = kwargs.get('batch_size')
    if exact is None and asked and _explicit_tiles(settings) == asked:
        exact = 'mask_eval_batch_size'
    governed = {'exact': exact} if exact else {}
    try:
        if _model_device(model) is None:
            result = model.eval(x, **kwargs)
            if asked:
                _note_tile_batch(asked, asked, exact or None, 'external')
            return result
        batch_size = kwargs.pop('batch_size', 8)
        from ._mask_tracing import _can_overlap, _overlap_eval

        if _can_overlap(model, x, kwargs):
            return _governed_eval(model, x, site=site, settings=settings,
                                  batch_size=batch_size, evaluate=_overlap_eval,
                                  **governed, **kwargs)
        return _governed_eval(model, x, site=site, settings=settings,
                              batch_size=batch_size, **governed, **kwargs)
    except RuntimeError as error:
        if deterministic:
            raise explain_nondeterministic(error) from error
        raise


#: Marks a batch whose tile record was not taken with its Cellpose call.
_UNTAKEN = object()


def _mask_fields_in_flight(settings):
    """How many resident batches Make Masks may run on the GPU at once (item 1226).

    ``gpu_fields_in_flight`` is read by the reader OPS uses
    (:func:`spacr._fields_in_flight.fields_in_flight_setting`), ``'auto'`` by
    default. One batch at a time without a CUDA device, when mask workers
    share the GPU (``mask_workers_per_gpu`` above 1), and for timelapse,
    z-stack and t-stack runs, whose calls are not the plain 2-D call.

    :param settings: the run settings.
    :returns: ``'auto'`` or a whole number of at least 1.
    :raises ValueError: when the setting is neither.
    """
    from ._fields_in_flight import fields_in_flight_setting
    from ._gpu_governor import _device_index

    asked = fields_in_flight_setting(settings)
    if (_device_index(None) is None or _shares_a_gpu(settings)
            or settings.get('timelapse') or settings.get('z_stack') or settings.get('t_stack')):
        return 1
    return asked


def _segment_in_flight(model, images, *, settings, **keywords):
    """One resident batch's Cellpose-SAM call, as a field in flight runs it (item 1226).

    The same :func:`_diameter_eval` call as before, on whatever thread runs
    it, with that thread's tile record taken before and after.

    :param model: the Cellpose model.
    :param images: the batch.
    :param settings: the run settings.
    :param keywords: the other keywords of :func:`_diameter_eval`.
    :returns: ``(masks, flows, tiles)``; ``tiles`` from
        :func:`spacr._gpu_governor._take_tile_batches`.
    """
    from .spacr_cellpose import parse_cellpose4_output

    _take_tile_batches()
    output = _diameter_eval(model, images, settings=settings, **keywords)
    masks, flows = parse_cellpose4_output(output)[:2]
    return masks, flows, _take_tile_batches()


def _shares_a_gpu(settings):
    """Whether this mask worker shares its GPU with others (item 801).

    Its Cellpose calls are governed under their own site name,
    ``mask_shared_gpu``, so the run log tells the two apart.
    """
    try:
        return int(settings.get('mask_workers_per_gpu') or 1) > 1
    except (TypeError, ValueError):
        return False


def _segmentation_input_channels(channels, extracted_count, model):
    """Give InstanSeg every selected intensity channel, object channel first.

    Other models retain their existing role-specific channel selection.
    ``extracted_count`` counts the intensity planes kept in each NPZ stack,
    before any generated mask planes are appended.
    """
    selected = list(channels)
    if getattr(model, "name", None) != "instanseg" or not selected:
        return selected
    first = selected[0]
    if first < 0 or first >= extracted_count:
        raise ValueError("InstanSeg object channel is outside the source stack")
    return [first] + [index for index in range(extracted_count)
                      if index != first]


def _write_native_mask_chunk(descriptor, chunk):
    """Write one bounded private payload chunk, checking cancellation on short writes."""
    import errno

    from .cancellation import checkpoint

    remaining = memoryview(chunk)
    while remaining:
        checkpoint()
        written = os.write(descriptor, remaining)
        if written <= 0:
            from .qt.i18n import tr
            raise OSError(errno.ENOSPC, tr('Native mask workspace write failed'))
        remaining = remaining[written:]


def _reserve_native_mask_file(descriptor, size):
    """Reserve physical space before extracting a native archive's numeric member."""
    import errno

    from .cancellation import checkpoint

    checkpoint()
    if hasattr(os, 'posix_fallocate'):
        try:
            os.posix_fallocate(descriptor, 0, size)
            checkpoint()
            return
        except OSError as error:
            if error.errno not in (errno.ENOSYS, errno.EOPNOTSUPP):
                raise
    remaining = size
    block = bytes(1024 * 1024)
    while remaining:
        chunk = block[:min(len(block), remaining)]
        _write_native_mask_chunk(descriptor, chunk)
        remaining -= len(chunk)
    os.fsync(descriptor)
    checkpoint()


def _close_native_mask_workspace(handle, workspace):
    """Close the raw mapping before removing its private directory on last-owner death.

    :param handle: raw mmap handle; it must not retain the NumPy map owner.
    :param workspace: TemporaryDirectory kept alive by the owner's finalizer.
    :returns: None.
    """
    try:
        handle.close()
    finally:
        workspace.cleanup()


@contextmanager
def _mask_archive_arrays(path, *, native=False, workspace=None, settings=None):
    """Borrow an archive's arrays until its complete Mask processing scope exits.

    Ordinary and legacy timelapse archives keep their eager loader. Native
    Z or T archives stream the original numeric NPY member to a physically
    reserved private file in the selected workspace, verify its ZIP CRC and NPY
    header/payload length, then expose a read-only plain ndarray view and its
    owning map. Retained source views and diagnostic tracebacks keep the map
    and private workspace alive until their last owner reference dies. Normal
    processing clears source aliases before completion; selected-channel
    batches remain independently writable copies.

    :param path: source NPZ archive to read without modifying it.
    :param native: enable private mapped storage only for native Z or T Mask.
    :param workspace: writable private staging parent; defaults to the archive
        directory. The generator supplies its already-created output folder.
    :param settings: optional shared settings for batch normalization replay.
    :returns: a context yielding the source array, filenames and optional owner.
    """
    if not native:
        from ._mask_batches import _open_batch as open_batch

        with open_batch(path, settings=settings) as archive:
            stack, filenames = archive['data'], archive['filenames']
        yield stack, filenames, None
        return

    import errno
    import shutil
    import tempfile
    import weakref
    import zipfile

    from .cancellation import checkpoint
    from .qt.i18n import tr

    checkpoint()
    workspace = (os.path.dirname(os.path.abspath(path)) if workspace is None
                 else os.fspath(workspace))
    stage = tempfile.TemporaryDirectory(prefix='.spacr-native-mask-', dir=workspace)
    mapped = None
    try:
        target = os.path.join(stage.name, 'data.npy')
        with zipfile.ZipFile(path) as archive:
            members = set(archive.namelist())
            member = archive.getinfo('data' if 'data' in members else 'data.npy')
            if shutil.disk_usage(stage.name).free < member.file_size:
                raise OSError(errno.ENOSPC,
                              tr('Native mask workspace needs more free disk space'), stage.name)
            descriptor = os.open(target, os.O_RDWR | os.O_CREAT | os.O_EXCL
                                 | getattr(os, 'O_BINARY', 0), 0o600)
            try:
                _reserve_native_mask_file(descriptor, member.file_size)
                os.lseek(descriptor, 0, os.SEEK_SET)
                written = 0
                with archive.open(member) as source:
                    while chunk := source.read(1024 * 1024):
                        _write_native_mask_chunk(descriptor, chunk)
                        written += len(chunk)
                if written != member.file_size:
                    raise ValueError(tr('Native mask numeric member is incomplete'))
                os.fsync(descriptor)
                checkpoint()
            finally:
                os.close(descriptor)
            filenames_member = 'filenames' if 'filenames' in members else 'filenames.npy'
            with archive.open(filenames_member) as source:
                filenames = np.load(source, allow_pickle=False)
        with open(target, 'rb') as source:
            np.lib.format.read_magic(source)
        mapped = np.load(target, mmap_mode='r', allow_pickle=False)
        weakref.finalize(mapped, _close_native_mask_workspace, mapped._mmap, stage)
        if mapped.dtype.hasobject or mapped.offset + mapped.nbytes != member.file_size:
            raise ValueError(tr('Native mask NPY header and numeric payload disagree'))
        checkpoint()
        yield np.asarray(mapped), filenames, mapped
    finally:
        if mapped is None:
            stage.cleanup()
        mapped = None


def _release_native_mask_pages(mapped, batch):
    """Optionally discard only private clean read-only source pages after an owned copy."""
    if mapped is None:
        return
    if (mapped.mode != 'r' or mapped.flags.writeable or not batch.flags.writeable
            or np.shares_memory(mapped, batch)):
        from .qt.i18n import tr
        raise ValueError(tr('Native mask batches must own writable data before releasing source pages'))
    import mmap

    advice = getattr(mmap, 'MADV_DONTNEED', None)
    release = getattr(mapped._mmap, 'madvise', None)
    if advice is not None and release is not None:
        try:
            release(advice)
        except (OSError, ValueError):
            pass


_ARCHIVE_STAGES = ('load', 'prep', 'segment', 'post', 'write', 'release')


def _new_archive_stages():
    """Zeroed per-archive stage seconds and field count for the timing record.

    ``load`` opens the archive, ``prep`` selects channels, filters and
    prepares each batch, ``segment`` is the model call (network and the
    model's own mask reconstruction), ``post`` merges, filters, counts and
    records objects, ``write`` saves the masks and ``release`` frees the
    archive. Timing reads the clock only; no array is touched.
    """
    stages = {stage: 0.0 for stage in _ARCHIVE_STAGES}
    stages['fields'] = 0
    return stages


def _add_stage(stages, stage, since):
    """Add the seconds since ``since`` to ``stages[stage]``; return the new clock."""
    now = time.perf_counter()
    stages[stage] += now - since
    return now


_MASK_MODEL_SESSION = contextvars.ContextVar('spacr_mask_model_session', default=None)
_MASK_MODEL_CONSTRUCTION_LOCK = threading.RLock()


@contextmanager
def _mask_model_session(settings=None):
    """Reuse calibrated-run models while retaining uncached construction for legacy requests."""
    from . import _mask_workers as workers

    from ._mask_batches import _AUTO_VRAM, _batch_size_request, _wants_auto_tiles

    enabled = (settings is None or _wants_auto_tiles(settings) or _batch_size_request(
        settings.get('_batch_size_request', settings.get('batch_size'))) == _AUTO_VRAM)
    current = _MASK_MODEL_SESSION.get() if enabled else None
    with _MASK_MODEL_CONSTRUCTION_LOCK:
        cache = (current if current is not None else workers._MODEL_CACHE) if enabled else None
        if cache is None and enabled:
            cache = dict(key=None, model=None, hits=0, loads=0)
    token = _MASK_MODEL_SESSION.set(cache)
    try:
        yield cache
    finally:
        _MASK_MODEL_SESSION.reset(token)


def _session_cached_mask_model(key, build):
    """Reuse the one existing model identity implementation within a context-local session."""
    from . import _mask_workers as workers

    cache = _MASK_MODEL_SESSION.get()
    with _MASK_MODEL_CONSTRUCTION_LOCK:
        previous = workers._MODEL_CACHE
        if cache is not None:
            workers._MODEL_CACHE = cache
        try:
            return workers._cached_model(key, build)
        finally:
            workers._MODEL_CACHE = previous


def _release_calibration_model():
    """Release coordinator weights before subprocess workers load their own models."""
    from ._mask_batches import _empty_cache

    cache = _MASK_MODEL_SESSION.get()
    if cache is None:
        return
    with _MASK_MODEL_CONSTRUCTION_LOCK:
        if cache.get('model') is None:
            return
        cache.update(key=None, model=None)
    gc.collect()
    _empty_cache()


def _mask_model_setup(settings, object_type, *, z_plan=None, t_plan=None,
                      channel_configuration=None):
    """Reuse the segmentation model, precision, backend and channel configuration."""
    from .settings import _get_object_settings
    from .utils import _get_cellpose_channels, build_cellpose_model

    if channel_configuration is None:
        _fill_cellpose_channel_positions(settings)
        channels_to_extract, cellpose_channels = _get_cellpose_channels(settings)
        channels = cellpose_channels.get(object_type, [])
    else:
        channels_to_extract, channels = channel_configuration
    object_settings = _get_object_settings(object_type, settings)
    model_name = object_settings['model_name']
    if object_type == 'pathogen' and settings.get('pathogen_model') is not None:
        model_name = settings['pathogen_model']
    from ._segmentation_backends import (_backend_name, _load_backend,
                                         _cellpose3_choice, _CELLPOSE3,
                                         _cellpose_dino_choice, _CELLPOSE_DINO,
                                         _prefixed_backend)
    segmentation_backend = _backend_name(
        settings.get('segmentation_backend', 'cellpose'))
    if _cellpose3_choice(model_name) is not None:
        segmentation_backend = _CELLPOSE3
    elif _cellpose_dino_choice(model_name) is not None:
        segmentation_backend = _CELLPOSE_DINO
    elif _prefixed_backend(model_name) is not None:
        segmentation_backend = _prefixed_backend(model_name)
    model_name = _pinned_object_model(settings, object_type, model_name, segmentation_backend)
    if segmentation_backend == 'cellpose':
        model_key = ('pathogen_model' if object_type == 'pathogen'
                     and settings.get('pathogen_model') is not None else f'{object_type}_model_name')
        model = build_cellpose_model(
            model_name, settings=settings, object_type=object_type,
            setting=model_key, cache=_session_cached_mask_model,
            factory=cp_models.CellposeModel)
    else:
        model = _load_backend(segmentation_backend, z_plan=z_plan,
                              t_plan=t_plan, model_name=model_name,
                              object_type=object_type)
    channels = _segmentation_input_channels(
        channels, len(channels_to_extract), model)
    return model, channels, segmentation_backend


def _mask_eval_options(settings, object_type, object_settings):
    """The ordinary two-dimensional evaluation options shared by probes and masks."""
    return dict(
        normalize=False, channel_axis=-1, min_size=object_settings['min_size'],
        progress=True,
        diameter=_eval_diameter(settings.get(f'{object_type}_diameter'),
                                object_type, object_settings['diameter']),
        flow_threshold=settings[f'{object_type}_flow_threshold'],
        cellprob_threshold=settings[f'{object_type}_cellprob_threshold'],
        resample=object_settings['resample'])


def _organelle_channel_position(settings):
    """Resolve the selected slot through the existing dense channel mapping."""
    from .utils import dense_mask_channel_positions

    raw = settings['organelle_channel']
    recorded = settings.get('cellpose_organelle_channel')
    return (int(recorded) if recorded is not None else
            dense_mask_channel_positions(settings).get(raw, raw))


def _organelle_model_setup(settings, object_type):
    """Reuse the existing organelle backend constructor for probes and actual masks."""
    method = settings['organelle_method']
    if method == 'cellpose':
        from .utils import _choose_model

        device = accelerator.torch_device()
        model_name = _pinned_object_model(
            settings, object_type, settings['organelle_model_name'], 'cellpose')
        return _session_cached_mask_model(
            ('organelle_cellpose', model_name, {'device': device}),
            partial(_choose_model, model_name, device, object_type=object_type,
                    restore_type=None, object_settings=_build_object_settings(settings)))
    if method == 'unet':
        return _load_unet_model(settings)
    return None


def _organelle_input_batch(batch, settings, channel, filenames, cell_mask_folder=None):
    """Share channel extraction, cell restriction and classical preprocessing with probes."""
    if batch.ndim == 4:
        images = batch[..., 0 if channel is None else channel].astype(np.float32)
    else:
        images = batch.astype(np.float32)
    if cell_mask_folder is not None:
        images = _apply_cell_mask(images, filenames, cell_mask_folder)
    return _preprocess_batch(images, settings)


def _organelle_eval_options(settings, object_type):
    """The unchanged public Cellpose options used by the organelle segmentation path."""
    return dict(normalize=False, channel_axis=-1, diameter=None,
                flow_threshold=settings[f'{object_type}_flow_threshold'],
                cellprob_threshold=settings[f'{object_type}_cellprob_threshold'],
                resample=settings.get(f'{object_type}_resample', True))


def _mask_calibration_setup(resident, settings, masks_dir, filename):
    """Select the actual tile-based backend and its existing prepared sample, or no model."""
    from .object_roles import enabled_organelle_roles, organelle_settings_view
    from .settings import _get_object_settings
    from .utils import prepare_batch_for_segmentation

    role = next((role for role in ('cell', 'nucleus', 'pathogen')
                 if settings.get(f'{role}_channel') is not None), None)
    if role is not None:
        model, channels, _backend = _mask_model_setup(settings, role)
        sample = prepare_batch_for_segmentation(np.take(resident, channels, axis=-1))
        return (model, [sample[0]],
                _mask_eval_options(settings, role, _get_object_settings(role, settings)),
                'mask_shared_gpu' if _shares_a_gpu(settings) else 'mask_sam')
    for role in enabled_organelle_roles(settings):
        view = organelle_settings_view(settings, role)
        if view.get('organelle_method') != 'cellpose':
            continue
        model = _organelle_model_setup(view, role)
        folder = os.path.join(os.fspath(masks_dir), 'cell_mask_stack')
        folder = (folder if view.get('organelle_mask_within_cells')
                  and _mask_folder_exists(folder) else None)
        images = _organelle_input_batch(
            resident, view, _organelle_channel_position(view), [filename], folder)
        sample = prepare_batch_for_segmentation(images[..., None])
        return model, [sample[0]], _organelle_eval_options(view, role), 'mask_organelle'
    return None, resident, {}, 'mask_sam'


def _restore_mask_calibration(settings, saved=None, *, context=None):
    """Restore the exact saved calibration before resolving a resumed batch plan."""
    calibration = ((saved or {}).get('calibration')
                   or (saved or {}).get('settings', {}).get('_mask_calibration'))
    if calibration:
        settings['_mask_calibration'] = dict(calibration)
    if settings.get('_mask_calibration'):
        return True
    from .run_journal import _resolved_parameters

    for parameters in _resolved_parameters(settings)['fields'].values():
        record = parameters.get('mask_batch', {})
        calibration = record.get('value', {}).get('calibration')
        if calibration and record.get('configuration', {}).get('calibration_context') == context:
            settings['_mask_calibration'] = dict(calibration)
            return True
    return False


def _mask_probe_eval(model, sample, settings, site, options, tiles):
    """Measure the requested tiles once, preserving evaluation routing and propagating OOM."""
    probe_settings = dict(settings or {}, gpu_adaptive_batch=False)
    if _explicit_tiles(settings):
        options = dict(options, exact=False)
    _mask_eval(model, sample, site=site, settings=probe_settings, batch_size=tiles, **options)


def _mask_batch_configuration(settings, order_sha256):
    """Describe the exact draw and tile policy used by either mask entry point."""
    from ._mask_batches import _batch_seed, _tile_cap

    calibration = settings.get('_mask_calibration') or {}
    return {
        'request': settings.get('_batch_size_request', settings.get('batch_size')),
        'mask_batch_seed': _batch_seed(settings),
        'mask_eval_batch_size': settings.get('mask_eval_batch_size', 0),
        'randomize': settings.get('randomize', True) is not False,
        'budget_source': calibration.get('budget_source', 'cpu'),
        'cap': _tile_cap(settings), 'order_sha256': order_sha256,
        'calibration_context': settings.get('_mask_calibration_context')}


def _validate_mask_batch_draw(settings, names, *, field_id=str):
    """Refuse a changed saved cohort before probing, grouping or skipping completed fields."""
    from ._mask_batches import _order_sha256
    from .run_journal import (_resolved_parameters, _resolved_parameter,
                              _resolved_field_id)

    names = list(names)
    configuration = _mask_batch_configuration(settings, _order_sha256(map(str, names)))
    context = _resolved_parameters(settings)
    for name in names:
        identity = _resolved_field_id(field_id(name))
        record = context['fields'].get(identity, {}).get('mask_batch')
        if record is not None or context.replay:
            _resolved_parameter(settings, identity, 'mask_batch',
                                record['source'] if record is not None else {}, configuration)


def _record_mask_batch(settings, field_id, source, membership):
    """Validate and journal one field against the common resolved batching policy."""
    from ._mask_batches import _resolved_tiles
    from .run_journal import _record_resolved_parameter, _resolved_parameter

    configuration = _mask_batch_configuration(settings, membership['order_sha256'])
    value = {key: membership[key] for key in ('batch', 'position', 'size')}
    value.update(tiles=membership.get('tiles', _resolved_tiles(settings, membership['size'])),
                 calibration=settings.get('_mask_calibration') or {})
    _resolved_parameter(settings, field_id, 'mask_batch', source, configuration)
    _record_resolved_parameter(settings, field_id, 'mask_batch', source, configuration, value)


def _tracking_workers(settings):
    """Workers of btrack tracking: ``n_jobs``, or cores minus 2 when blank.

    :param settings: the run settings.
    :returns: at least 1.
    """
    from .resource_log import _user_workers
    return _user_workers(settings.get('n_jobs'), lambda: (os.cpu_count() or 1) - 2)


def _say_excluded_frames(name, acquired, kept):
    """Say that image quality control shortened a series, which renumbers its frames."""
    if kept < acquired:
        print(f'{name}: image quality control left out {acquired - kept} of {acquired} frames; '
              'the frame column of the tracks table counts the remaining frames.')


def _series_must_restart(name, pending, filenames):
    """Whether a tracked series with some masks on disk is segmented whole again.

    Track ids hold only within one linking pass, so linking the missing
    frames alone would reuse the ids of the frames already written.

    :param name: the series' batch name, for the message.
    :param pending: the frames without a usable mask.
    :param filenames: every frame of the series.
    """
    if not 0 < len(pending) < len(filenames):
        return False
    print(f'{name}: {len(filenames) - len(pending)} of {len(filenames)} frames already have '
          'masks; the whole series is segmented and tracked again so track ids stay consistent.')
    return True


def generate_cellpose_masks_sam(src, settings, object_type, *, batch_paths=None,
                                on_batch_done=None, run_qc=True,
                                progress_share=None):
    """Segment one object channel across all ``.npz`` batches under ``src`` using Cellpose-SAM.

    Loads the ``cpsam`` pretrained model — or, when
    ``<object_type>_model_name`` (or ``pathogen_model``) names a checkpoint
    the user trained, that checkpoint — iterates over each pre-batched
    ``.npz`` file, applies perimeter merging and area/border filtering to 2-D
    masks, and optionally filters objects by their absolute mean intensity
    in the original own-channel image. It then optionally tracks timelapse
    objects, saves per-image ``.npy`` masks, and records per-object counts to
    the run's SQLite database. Time-stack archives must contain one filename
    per timepoint, regardless of the declared time-axis position; each raw
    filename identifies that timepoint's ``(Z, Y, X, C)`` volume, or its
    ``(Y, X, C)`` image for a flat ``TYX`` series. Whole-plate motility analysis
    belongs to :func:`spacr.core.preprocess_generate_masks` after all object
    masks have been merged with their images; this generator does not run it.

    An object whose model setting reads ``cellpose3:<model or weights
    path>``, or any object when ``segmentation_backend`` is ``'cellpose3'``,
    is segmented by ``_cellpose3_masks`` in the Cellpose 3 backend's own
    environment; what it returns enters the same lines as a Cellpose-SAM
    result, so the saved masks and the database rows are written the same.
    One whose model setting reads ``cellpose_dino:<checkpoint path>`` is
    segmented by the Cellpose-DINO backend's worker, which takes the very
    ``eval`` call a Cellpose-SAM model takes and returns its shapes. So is one whose model setting carries a StarDist, InstanSeg or
    Omnipose prefix (``stardist:<model>`` and the rest),
    each in its own backend's worker.

    :param src: The ``masks`` folder: its ``.npz`` image-stack batches, or the ``batch_plan.json`` the batches are built from in memory.
    :param settings: Pipeline settings dict; canonicalized via
        :func:`spacr.settings.set_default_settings_preprocess_generate_masks`.
    :param object_type: ``'cell'``, ``'nucleus'``, ``'pathogen'`` or
        ``'organelle'``; drives channel/threshold lookups and output folder name.
    :param batch_paths: optional exclusive worker assignment of NPZ paths under
        ``src``. One model is reused across the assignment; ``None`` keeps the
        ordinary whole-directory run. An empty assignment loads no model.
    :param on_batch_done: optional callable receiving the archive path after
        its selected fields have completed. Failed archives are not reported.
    :param progress_share: optional ``(roles_done, roles_in_all)``. When given,
        one ``Progress: n/total`` line is printed after every segmented batch
        of fields, counting the fields of all the roles of the run, so the run
        bar moves during the segmentation and not only when a role ends.
    :param run_qc: False lets a parallel coordinator run shared QC once after
        every worker finishes, instead of writing reports from each worker.
    :returns: None.
    """
    from ._segmentation_backends import _CELLPOSE3
    from .utils import print_progress
    from .utils import (_masks_to_masks_stack, all_elements_match,
                        prepare_batch_for_segmentation, _get_cellpose_channels,
                        _resolve_cellpose_pretrained)
    from .io import (_check_masks, _create_database, _get_avg_object_size,
                     _listdir_visible, _save_array_atomic,
                     _save_object_counts_to_database)
    from .timelapse import (_npz_to_movie, _btrack_track_cells, _trackpy_track_cells,
                            _trackastra_track_cells, _ultrack_track_cells,
                            _timeflows_track_cells, _sam2_track_cells,
                            _timepose_track_cells)
    from .plot import plot_cellpose4_output
    from .settings import set_default_settings_preprocess_generate_masks, _get_object_settings
    from .spacr_cellpose import parse_cellpose4_output
    from .cancellation import checkpoint as cancellation_checkpoint
    from dataclasses import replace
    from .zstack import as_t_first

    if on_batch_done is not None and not callable(on_batch_done):
        raise ValueError('on_batch_done must be callable or None')
    from ._mask_batches import _batch_paths as _planned_batch_paths

    paths = (_assigned_mask_archives(src, batch_paths) if batch_paths is not None
             else _planned_batch_paths(src, _listdir_visible))
    if batch_paths is not None and not paths:
        return

    gc.collect()
    from .accelerator import is_gpu
    if not is_gpu():
        print('Torch GPU is not available, using CPU')

    settings['src'] = src

    from .run_journal import _resolved_parameters

    _resolved_parameters(settings)
    settings = set_default_settings_preprocess_generate_masks(settings)

    if settings['verbose']:
        settings_df = pd.DataFrame(list(settings.items()), columns=['setting_key', 'setting_value'])
        settings_df['setting_value'] = settings_df['setting_value'].apply(str)
        display(settings_df)

    figuresize=10
    timelapse = settings.get('timelapse', False)

    if timelapse:
        timelapse_displacement = settings['timelapse_displacement']
        timelapse_frame_limits = settings['timelapse_frame_limits']
        timelapse_memory = settings['timelapse_memory']
        timelapse_remove_transient = settings['timelapse_remove_transient']
        timelapse_mode = settings['timelapse_mode']
        timelapse_objects = settings['timelapse_objects']

    batch_size = settings['batch_size']

    cellprob_threshold = settings[f'{object_type}_cellprob_threshold']
    flow_threshold = settings[f'{object_type}_flow_threshold']
    object_settings = _get_object_settings(object_type, settings)

    z_plan = _z_stack_plan(settings)

    t_plan = _t_stack_plan(settings)
    z_plan = _reconcile_z_and_t_plans(z_plan, t_plan, timelapse=timelapse)

    from .utils import _validated_intensity_bounds
    intensity_bounds = _validated_intensity_bounds(
        settings.get(f'{object_type}_min_intensity', 0),
        settings.get(f'{object_type}_max_intensity', 0))
    from .qt.mask_engine import filters_need_intensity, settings_filters
    object_filters = settings_filters(settings, object_type)
    filter_by_raw_intensity = (any(value > 0 for value in intensity_bounds)
                               or filters_need_intensity(object_filters))

    if t_plan is not None:
        beta_mode = None if t_plan.z_axis is None else t_plan.z_mode
    elif z_plan is not None:
        beta_mode = z_plan.mode
    else:
        beta_mode = None

    _fill_cellpose_channel_positions(settings)
    from .io import _validate_normalized_source_channels
    from .utils import dense_mask_channel_positions
    expected_channels = list(dense_mask_channel_positions(settings))
    for path in paths:
        _validate_normalized_source_channels(path, expected_channels, required=False)

    channels_to_extract, cellpose_channels = _get_cellpose_channels(settings)
    channels = cellpose_channels.get(object_type, [])

    if len(channels) == 0:
        raise ValueError(f"No valid channels defined for object_type '{object_type}'.")

    if settings['verbose']:
        print(channels)

    model, channels, segmentation_backend = _mask_model_setup(
        settings, object_type, z_plan=z_plan, t_plan=t_plan,
        channel_configuration=(channels_to_extract, channels))
    _note_the_diameter(settings, object_type)
    count_loc = os.path.join(_layout_project(src), 'measurements', 'measurements.db')
    os.makedirs(_layout_project(src)+'/measurements', exist_ok=True)
    from .measurement_store import ensure_store
    ensure_store(count_loc)

    average_sizes = []
    average_count = []
    fields_done, fields_in_all = 0, 0
    if progress_share is not None:
        for archive in paths:
            try:
                with open_mask_batch(archive, allow_pickle=True, settings=settings) as opened:
                    fields_in_all += len(opened['filenames'])
            except (OSError, KeyError, ValueError):
                fields_in_all += 1
    halted = []

    def archive_steps(file_index, path):
        """Segment one archive, handing each Cellpose-SAM call out as a field in flight (item 1226).

        A generator: at each plain 2-D Cellpose-SAM call it yields
        ``(images, keywords, bytes)`` and is sent back a one-item list holding
        ``(masks, flows, tiles)``, so the call may run on a helper thread while
        earlier batches are filtered and saved here. The list is emptied on
        receipt, so the driver holds no reference to a finished batch while
        the next one is segmented. Every other route runs inline, as before.
        """
        nonlocal batch_size, fields_done
        cancellation_checkpoint()
        stages = _new_archive_stages()
        clock = time.perf_counter()
        name = os.path.basename(path)
        name, ext = os.path.splitext(name)
        output_folder = os.path.join(os.path.dirname(path), object_type+'_mask_stack')
        _prepare_mask_folder(output_folder)
        overall_average_size = 0

        with _mask_archive_arrays(
                path, native=(t_plan is not None or z_plan is not None)
                and not timelapse,
                workspace=output_folder if os.path.isdir(output_folder) else None,
                settings=settings) as (stack, filenames, source_map):
            clock = _add_stage(stages, 'load', clock)
            try:
                archive_t_plan = t_plan
                if t_plan is not None:
                    _require_t_axis(stack, t_plan, path)
                    stack = as_t_first(stack, t_plan)
                    if filenames.ndim != 1 or len(filenames) != stack.shape[0]:
                        raise ValueError(
                            f"t_stack requires one filename per timepoint in "
                            f"{os.path.basename(path)}: time axis has length "
                            f"{stack.shape[0]}, filenames have shape {filenames.shape}")
                    archive_t_plan = replace(
                        t_plan, t_axis=0,
                        z_axis=1 if t_plan.z_axis is not None else None)
                elif z_plan is not None:
                    _require_z_axis(stack, z_plan, path)

                for filename in filenames:
                    output_path = os.path.join(output_folder, filename)
                    if _mask_exists(output_path) and not (
                            z_plan is None and t_plan is None and _mask_replay(settings)):
                        print(f"File {filename} already exists in the output folder. Skipping...")

                if timelapse:
                    trackable_objects = ['cell','nucleus','pathogen']
                    if not all_elements_match(settings['timelapse_objects'], trackable_objects):
                        print(f'timelapse_objects {settings["timelapse_objects"]} must be a subset of {trackable_objects}')
                        halted.append(path)
                        return

                    if len(stack) != batch_size:
                        print(f'Changed batch_size:{batch_size} to {len(stack)}, data length:{len(stack)}')
                        settings['timelapse_batch_size'] = len(stack)
                        batch_size = len(stack)
                    if isinstance(timelapse_frame_limits, list):
                        if len(timelapse_frame_limits) >= 2:
                            stack = stack[timelapse_frame_limits[0]: timelapse_frame_limits[1]]
                            filenames = filenames[timelapse_frame_limits[0]: timelapse_frame_limits[1]]
                            batch_size = len(stack)
                            print(f'Cut batch at indecies: {timelapse_frame_limits}, New batch_size: {batch_size} ')

                batch_starts = range(0, stack.shape[0], batch_size) if len(stack) else ()
                for i in batch_starts:
                    cancellation_checkpoint()
                    clock = time.perf_counter()
                    mask_stack = []
                    selected_channels = (channels if z_plan is not None or t_plan is not None
                                         or stack.shape[-1] != 1 else [0])
                    batch = np.take(stack[i:i + batch_size], selected_channels, axis=-1)
                    _release_native_mask_pages(source_map, batch)


                    batch_filenames = filenames[i: i+batch_size].tolist()
                    from .image_quality import filter_batch
                    acquired = len(batch_filenames)
                    batch, batch_filenames = filter_batch(batch, batch_filenames, settings)
                    if timelapse and object_type in timelapse_objects:
                        _say_excluded_frames(name, acquired, len(batch_filenames))

                    if not settings['plot'] and not (
                            z_plan is None and t_plan is None and _mask_replay(settings)):
                        pending = _check_masks(
                            batch, batch_filenames, output_folder,
                            resume=settings.get('resume', False))
                        if not (timelapse and object_type in timelapse_objects
                                and _series_must_restart(name, pending[1], batch_filenames)):
                            batch, batch_filenames = pending
                    if batch.size == 0:
                        del batch
                        clock = _add_stage(stages, 'prep', clock)
                        continue

                    cp_batch = prepare_batch_for_segmentation(batch)
                    batch_list = [cp_batch[i] for i in range(cp_batch.shape[0])]
                    stages['fields'] += len(batch_list)

                    if timelapse:
                        movie_path = os.path.join(_layout_project(src), 'movies')
                        os.makedirs(movie_path, exist_ok=True)
                        save_path = os.path.join(movie_path, f'timelapse_{object_type}_{name}.mp4')
                        _npz_to_movie(cp_batch, batch_filenames, save_path, fps=2)


                    clock = _add_stage(stages, 'prep', clock)
                    beta_intensity = t_result = z_results = result = None
                    taken = _UNTAKEN
                    _take_tile_batches()
                    if z_plan is None and t_plan is None and segmentation_backend == _CELLPOSE3:
                        masks, flows = _cellpose3_masks(
                            model, batch_list, settings, object_type,
                            min_size=object_settings['min_size'],
                            default_diameter=object_settings['diameter'],
                            batch_size=_explicit_tiles(settings) or max(8, len(batch_list)),
                            field_ids=batch_filenames)
                    elif z_plan is None and t_plan is None and _estimates_per_image(
                            settings, object_type):
                        masks, flows, estimates = _per_image_diameter_masks(
                            model, batch_list,
                            dict(normalize=False, channel_axis=-1,
                                 min_size=object_settings['min_size'],
                                 progress=True,
                                 flow_threshold=flow_threshold,
                                 cellprob_threshold=cellprob_threshold,
                                 resample=object_settings['resample']),
                            _eval_diameter(
                                settings.get(f'{object_type}_diameter'),
                                object_type, object_settings['diameter']),
                            site=('mask_shared_gpu' if _shares_a_gpu(settings)
                                  else 'mask_sam'),
                            settings=settings, field_ids=batch_filenames,
                            object_type=object_type)
                        measured = [value for value in estimates if value]
                        if measured:
                            _note_the_diameter(
                                {**settings, f'{object_type}_diameter': 'auto'},
                                object_type, float(np.median(measured)))
                    elif z_plan is None and t_plan is None:
                        eval_kwargs = _mask_eval_options(settings, object_type, object_settings)
                        box = yield batch_list, {
                            'site': ('mask_shared_gpu' if _shares_a_gpu(settings)
                                     else 'mask_sam'),
                            'object_type': object_type, 'field_ids': batch_filenames,
                            'batch_size': _eval_tile_batch(settings, len(batch_list)),
                            **eval_kwargs}, cp_batch.nbytes
                        masks, flows, taken = box.pop()
                    else:
                        z_eval_kwargs = dict(
                            batch_size=_explicit_tiles(settings) or 1,
                            normalize=False,
                            channel_axis=-1,
                            min_size=object_settings['min_size'],
                            progress=True,
                            diameter=_eval_diameter(
                                settings.get(f'{object_type}_diameter'),
                                object_type, object_settings['diameter']),
                            flow_threshold=flow_threshold,
                            cellprob_threshold=cellprob_threshold,
                            resample=object_settings['resample'],
                        )
                        if t_plan is not None:
                            masks, t_result, beta_intensity = _segment_timepoints_with_t(
                                cp_batch, model, archive_t_plan, z_eval_kwargs
                            )
                            if settings['verbose']:
                                for note in t_result.notes:
                                    print(f"[4D] {name}: {note}")
                                for filename, result in zip(batch_filenames,
                                                            t_result.z_results):
                                    for note in result.notes:
                                        print(f"[4D] {filename}: {note}")
                        else:
                            masks, z_results, beta_intensity = _segment_volumes_with_z(
                                batch_list, model, z_plan, z_eval_kwargs
                            )
                            if settings['verbose']:
                                for filename, result in zip(batch_filenames, z_results):
                                    for note in result.notes:
                                        print(f"[3D] {filename}: {note}")
                        flows = None

                    tiles = _take_tile_batches() if taken is _UNTAKEN else taken
                    clock = _add_stage(stages, 'segment', clock)
                    filter_images = batch if beta_mode is None else beta_intensity
                    if filter_by_raw_intensity:
                        filter_z_axis = (0 if archive_t_plan is not None and archive_t_plan.z_axis is not None
                                         else (z_plan.z_axis or 0) if z_plan is not None
                                         else None)
                        projection = (archive_t_plan.projection if archive_t_plan is not None
                                      else z_plan.projection if z_plan is not None else None)
                        filter_images = _raw_filter_images(
                            src, batch_filenames, batch_list, masks,
                            settings.get(f'{object_type}_channel'),
                            z_axis=filter_z_axis, projection=projection)

                    if beta_mode is None or beta_mode == 'project' or all(
                            np.ndim(mask) == 2 for mask in masks):
                        masks = merge_split_filter_masks(
                            masks=masks,
                            intensity_images=filter_images,
                            settings=settings,
                            object_type=object_type,
                            batch_filenames=batch_filenames,
                        )
                    else:
                        print(
                            f"merge_split_filter_masks({object_type}): skipped — the "
                            f"perimeter and area operations are 2-D only and would be "
                            f"applied per z plane, breaking the 3-D labels that "
                            f"z_segmentation_mode='{beta_mode}' just produced"
                        )
                        if filter_by_raw_intensity or object_filters:
                            from .utils import _filter_objects
                            planes = (filter_images if filter_images is not None
                                      else [None] * len(masks))
                            masks = [_filter_objects(
                                np.asarray(mask).copy(), plane,
                                min_intensity=intensity_bounds[0], max_intensity=intensity_bounds[1],
                                filters=object_filters)
                                for mask, plane in zip(masks, planes)]

                    if timelapse:
                        if settings['plot']:
                            plot_cellpose4_output(batch_list, masks, flows, cmap='inferno', figuresize=figuresize, nr=1, print_object_number=True)

                        _save_object_counts_to_database(masks, object_type, batch_filenames, count_loc, added_string='_timelapse')
                        if object_type in timelapse_objects:
                            if timelapse_mode == 'btrack':
                                if not timelapse_displacement is None:
                                    radius = timelapse_displacement
                                else:
                                    radius = 100

                                n_jobs = _tracking_workers(settings)

                                mask_stack = _btrack_track_cells(src=src,
                                                                 name=name,
                                                                 batch_filenames=batch_filenames,
                                                                 object_type=object_type,
                                                                 plot=settings['plot'],
                                                                 save=settings['save'],
                                                                 masks_3D=masks,
                                                                 mode=timelapse_mode,
                                                                 timelapse_remove_transient=timelapse_remove_transient,
                                                                 radius=radius,
                                                                 n_jobs=n_jobs,
                                                                 batch_list=None,
                                                                 optimizer_time_limit_s=120,
                                                                 optimizer_mip_gap=0.01,
                                                                 run_optimization=True,
                                                                 max_objects_for_optimization=20000)

                            if timelapse_mode == 'trackastra':
                                mask_stack = _trackastra_track_cells(
                                    src=src,
                                    name=name,
                                    batch_filenames=batch_filenames,
                                    object_type=object_type,
                                    masks=masks,
                                    images=batch,
                                    timelapse_remove_transient=timelapse_remove_transient,
                                    plot=settings['plot'],
                                    save=settings['save'],
                                    mode=timelapse_mode,
                                    model_name=settings.get('trackastra_model', 'general_2d'),
                                    linking_mode=settings.get('trackastra_linking', 'greedy'))

                            elif timelapse_mode == 'ultrack':
                                mask_stack = _ultrack_track_cells(
                                    src=src,
                                    name=name,
                                    batch_filenames=batch_filenames,
                                    object_type=object_type,
                                    masks=masks,
                                    images=batch,
                                    timelapse_remove_transient=timelapse_remove_transient,
                                    plot=settings['plot'],
                                    save=settings['save'],
                                    mode=timelapse_mode,
                                    max_distance=settings.get('ultrack_max_distance', 25.0),
                                    division_weight=settings.get('ultrack_division_weight', -0.1),
                                    contour_sigma=settings.get('ultrack_contour_sigma', 0.0),
                                    n_workers=settings.get('ultrack_n_workers', 1))

                            elif timelapse_mode == 'timeflows':
                                mask_stack = _timeflows_track_cells(
                                    src=src,
                                    name=name,
                                    batch_filenames=batch_filenames,
                                    object_type=object_type,
                                    masks=masks,
                                    images=batch,
                                    timelapse_remove_transient=timelapse_remove_transient,
                                    plot=settings['plot'],
                                    save=settings['save'],
                                    mode=timelapse_mode,
                                    model_path=settings.get('timeflows_model'))

                            elif str(timelapse_mode).startswith('timepose'):
                                mask_stack = _timepose_track_cells(
                                    src=src,
                                    name=name,
                                    batch_filenames=batch_filenames,
                                    object_type=object_type,
                                    masks=masks,
                                    images=batch,
                                    timelapse_remove_transient=timelapse_remove_transient,
                                    plot=settings['plot'],
                                    save=settings['save'],
                                    mode=timelapse_mode)

                            elif timelapse_mode == 'sam2':
                                mask_stack = _sam2_track_cells(
                                    src=src,
                                    name=name,
                                    batch_filenames=batch_filenames,
                                    object_type=object_type,
                                    masks=masks,
                                    images=batch,
                                    timelapse_remove_transient=timelapse_remove_transient,
                                    plot=settings['plot'],
                                    save=settings['save'],
                                    mode=timelapse_mode)

                            if timelapse_mode == 'trackpy' or timelapse_mode == 'iou':
                                if timelapse_mode == 'iou':
                                    track_by_iou = True
                                else:
                                    track_by_iou = False

                                mask_stack = _trackpy_track_cells(src=src,
                                                                  name=name,
                                                                  batch_filenames=batch_filenames,
                                                                  object_type=object_type,
                                                                  masks=masks,
                                                                  timelapse_displacement=timelapse_displacement,
                                                                  timelapse_memory=timelapse_memory,
                                                                  timelapse_remove_transient=timelapse_remove_transient,
                                                                  plot=settings['plot'],
                                                                  save=settings['save'],
                                                                  mode=timelapse_mode,
                                                                  track_by_iou=track_by_iou)
                            if settings.get('timelapse_lineage'):
                                from .timelapse import _run_lineage_step
                                _run_lineage_step(src, name, object_type, timelapse_mode, settings,
                                                  frame_sources=batch_filenames, label_stack=mask_stack,
                                                  images=batch)
                            if settings.get('timelapse_division_analysis'):
                                from .division_analysis import _run_division_step
                                _run_division_step(src, name, object_type, timelapse_mode, settings,
                                                   label_stack=mask_stack, images=batch)
                            if settings.get('timelapse_events'):
                                from .timelapse import _run_event_features_step
                                _run_event_features_step(src, name, object_type, mask_stack, batch, timelapse_mode, settings)
                        else:
                            mask_stack = _masks_to_masks_stack(masks)
                    else:
                        print("saving to DB")
                        _save_object_counts_to_database(masks, object_type, batch_filenames, count_loc, added_string='_before_filtration')
                        mask_stack = _masks_to_masks_stack(masks)

                    if not np.any(mask_stack):
                        avg_num_objects_per_image, average_obj_size = 0, 0
                    else:
                        avg_num_objects_per_image, average_obj_size = _get_avg_object_size(mask_stack)

                    average_count.append(avg_num_objects_per_image)
                    average_sizes.append(average_obj_size)
                    overall_average_size = np.mean(average_sizes) if len(average_sizes) > 0 else 0
                    overall_average_count = np.mean(average_count) if len(average_count) > 0 else 0
                    print(f'Found {overall_average_count} {object_type}/FOV. average size: {overall_average_size:.3f} px2')

                    if not timelapse:
                        if settings['plot']:
                            if flows is None:
                                reason = (f"z_segmentation_mode='{beta_mode}'"
                                          if beta_mode else "the 4D path")
                                print(
                                    f"plot skipped: {reason} does not produce the "
                                    f"per-image flow images this plot needs. Inspect the "
                                    f"saved .npy masks instead."
                                )
                            else:
                                plot_cellpose4_output(batch_list, masks, flows, cmap='inferno', figuresize=figuresize, nr=len(batch_list))

                    clock = _add_stage(stages, 'post', clock)
                    if settings['save']:
                        field_shape = _field_shape_of(batch)
                        mask_stack = [_as_uint16_mask(_mask_at_field_size(
                            mask, field_shape, object_type))
                            for mask in mask_stack]
                        for mask_index, mask in enumerate(mask_stack):
                            output_filename = os.path.join(output_folder, batch_filenames[mask_index])
                            _write_mask(output_filename, mask)
                        _record_field_tiles(_layout_project(src), batch_filenames,
                                            {object_type: tiles})
                        mask_stack = []
                        batch_filenames = []
                    clock = _add_stage(stages, 'write', clock)
                    if progress_share is not None:
                        fields_done += len(batch_list)
                        roles_done, roles_in_all = progress_share
                        print_progress(roles_done * fields_in_all + fields_done,
                                       roles_in_all * fields_in_all, n_jobs=1,
                                       time_ls=None, batch_size=None,
                                       operation_type=f'{object_type}_mask_gen')

                    del batch, cp_batch, batch_list, masks, flows, filter_images, mask_stack
                    beta_intensity = t_result = z_results = result = mask = planes = None

                del stack, filenames
            finally:
                stack = source_map = None
        gc.collect()
        _add_stage(stages, 'release', clock)
        if on_batch_done is not None:
            on_batch_done(path)
        from ._mask_workers import _announce_archive
        _announce_archive(path, stages)

    from ._fields_in_flight import FieldsInFlight
    from ._gpu_governor import _device_index

    flight = FieldsInFlight(_mask_fields_in_flight(settings), index=_device_index(None),
                            settings=settings, where=f'{object_type} masks')
    live = []

    def advance(steps, box):
        """Run one archive to its next Cellpose call and hand that call to the flight.

        :param steps: the archive generator.
        :param box: ``None`` to start it, else a one-item list with the
            result of its last call, which the generator empties.
        """
        try:
            images, keywords, unit_bytes = steps.send(box)
        except StopIteration:
            live.remove(steps)
            return []
        return flight.submit(
            steps, lambda: _segment_in_flight(model, images, settings=settings, **keywords),
            unit_bytes)

    def settle(done):
        """Send each finished call back to its archive, oldest first."""
        while done and not halted:
            steps, result = done.pop(0)
            box = [result]
            del result
            done.extend(advance(steps, box))

    try:
        for file_index, path in enumerate(paths):
            steps = archive_steps(file_index, path)
            live.append(steps)
            settle(advance(steps, None))
            if halted:
                return
        while not halted:
            done = flight.finish()
            if not done:
                break
            settle(done)
        if halted:
            return
    finally:
        flight.close(cancel=True)
        for steps in tuple(live):
            steps.close()
    if flight.most > 1 or flight.lowered:
        summary = flight.report()
        print(f"{object_type} masks: gpu_fields_in_flight {summary['setting']}: at most "
              f"{summary['most_at_once']} batch(es) on the GPU at once, "
              f"{summary['per_field_gib']} GiB each, lowered {summary['lowered']} time(s)")

    if (timelapse and settings.get('timelapse_division_analysis')
            and settings.get('timelapse_division_prediction')):
        from .division_prediction import _predict_after_run

        _predict_after_run(src, object_type, settings['timelapse_mode'], settings)
    from .accelerator import empty_cache as _release_device_cache
    _release_device_cache(torch)
    if run_qc:
        _run_seg_qc(src, settings, object_type)
    return

def generate_cellpose_masks(src, settings, object_type):
    """Segment one object channel across all ``.npz`` batches under ``src`` using a chosen Cellpose model.

    Selects the model via :func:`spacr.utils._choose_model` (stock or custom),
    runs per-batch inference with the object-specific channel/threshold
    settings, applies :func:`spacr.utils._filter_cp_masks`, optionally tracks
    timelapse objects, and writes ``.npy`` masks plus per-object counts.

    Whole-plate motility analysis runs through
    :func:`spacr.core.preprocess_generate_masks` after frame merging, rather
    than within this per-object generator.

    :param src: The ``masks`` folder: its ``.npz`` image-stack batches, or the ``batch_plan.json`` the batches are built from in memory.
    :param settings: Pipeline settings dict; canonicalized via
        :func:`spacr.settings.set_default_settings_preprocess_generate_masks`.
    :param object_type: ``'cell'``, ``'nucleus'``, or ``'pathogen'``; drives
        channel/threshold lookups and output folder name.
    :returns: None.
    """
    from .utils import _masks_to_masks_stack, _filter_cp_masks, _get_cellpose_channels, _choose_model, all_elements_match, prepare_batch_for_segmentation
    from .io import (_check_masks, _create_database, _get_avg_object_size,
                     _listdir_visible, _save_array_atomic,
                     _save_object_counts_to_database)
    from .timelapse import _npz_to_movie, _btrack_track_cells, _trackpy_track_cells
    from .plot import plot_cellpose4_output
    from .settings import set_default_settings_preprocess_generate_masks, _get_object_settings
    from .spacr_cellpose import parse_cellpose4_output
    from .cancellation import checkpoint as cancellation_checkpoint
    
    gc.collect()
    from .accelerator import is_gpu
    if not is_gpu():
        print('Torch GPU is not available, using CPU')
        
    settings['src'] = src
    
    from .run_journal import _resolved_parameters

    _resolved_parameters(settings)
    settings = set_default_settings_preprocess_generate_masks(settings)

    _refuse_t_stack(settings, 'object.generate_cellpose_masks')

    if settings['verbose']:
        settings_df = pd.DataFrame(list(settings.items()), columns=['setting_key', 'setting_value'])
        settings_df['setting_value'] = settings_df['setting_value'].apply(str)
        display(settings_df)
        
    figuresize=10
    timelapse = settings.get('timelapse', False)

    if timelapse:
        timelapse_displacement = settings['timelapse_displacement']
        timelapse_frame_limits = settings['timelapse_frame_limits']
        timelapse_memory = settings['timelapse_memory']
        timelapse_remove_transient = settings['timelapse_remove_transient']
        timelapse_mode = settings['timelapse_mode']
        timelapse_objects = settings['timelapse_objects']
    
    batch_size = settings['batch_size']
    
    cellprob_threshold = settings[f'{object_type}_cellprob_threshold']

    flow_threshold = settings[f'{object_type}_flow_threshold']

    object_settings = _get_object_settings(object_type, settings)
    
    model_name = object_settings['model_name']
    
    from ._mask_batches import _batch_paths as _planned_batch_paths

    paths = _planned_batch_paths(src, _listdir_visible)
    _fill_cellpose_channel_positions(settings)
    from .io import _validate_normalized_source_channels
    from .utils import dense_mask_channel_positions
    expected_channels = list(dense_mask_channel_positions(settings))
    for path in paths:
        _validate_normalized_source_channels(path, expected_channels, required=False)

    channels_to_extract, cellpose_channels = _get_cellpose_channels(settings)

    if settings['verbose']:
        print(cellpose_channels)
        
    if object_type not in cellpose_channels:
        raise ValueError(f"Error: No channels were specified for object_type '{object_type}'. Check your settings.")
    
    channels = cellpose_channels[object_type]

    device = accelerator.torch_device()
    
    if object_type == 'pathogen' and not settings['pathogen_model'] is None:
        model_name = settings['pathogen_model']
    
    model_name = _pinned_object_model(settings, object_type, model_name, 'cellpose')
    model = _choose_model(model_name, device, object_type=object_type, restore_type=None, object_settings=object_settings)
    if settings.get('save'):
        try:
            from .image_store import _record_make_masks_provenance

            _record_make_masks_provenance(src, object_type, model_name, settings, object_settings)
        except Exception as error:
            print(f"mask provenance not recorded in fov.ome.zarr: {error}")

    count_loc = os.path.join(_layout_project(src), 'measurements', 'measurements.db')
    os.makedirs(_layout_project(src)+'/measurements', exist_ok=True)
    from .measurement_store import ensure_store
    ensure_store(count_loc)
    
    average_sizes = []
    average_count = []
    for file_index, path in enumerate(paths):
        cancellation_checkpoint()
        name = os.path.basename(path)
        name, ext = os.path.splitext(name)
        output_folder = os.path.join(os.path.dirname(path), object_type+'_mask_stack')
        _prepare_mask_folder(output_folder)
        overall_average_size = 0
        
        with open_mask_batch(path, settings=settings) as data:
            stack = data['data']
            filenames = data['filenames']
            
            for i, filename in enumerate(filenames):
                output_path = os.path.join(output_folder, filename)
                
                if _mask_exists(output_path) and not _mask_replay(settings):
                    print(f"File {filename} already exists in the output folder. Skipping...")
                    continue
        
        if timelapse:

            trackable_objects = ['cell','nucleus','pathogen']
            if not all_elements_match(settings['timelapse_objects'], trackable_objects):
                print(f'timelapse_objects {settings["timelapse_objects"]} must be a subset of {trackable_objects}')
                return

            if len(stack) != batch_size:
                print(f'Changed batch_size:{batch_size} to {len(stack)}, data length:{len(stack)}')
                settings['timelapse_batch_size'] = len(stack)
                batch_size = len(stack)
                if isinstance(timelapse_frame_limits, list):
                    if len(timelapse_frame_limits) >= 2:
                        stack = stack[timelapse_frame_limits[0]: timelapse_frame_limits[1], :, :, :].astype(stack.dtype)
                        filenames = filenames[timelapse_frame_limits[0]: timelapse_frame_limits[1]]
                        batch_size = len(stack)
                        print(f'Cut batch at indecies: {timelapse_frame_limits}, New batch_size: {batch_size} ')
        
        for i in range(0, stack.shape[0], batch_size):
            cancellation_checkpoint()
            mask_stack = []
            if stack.shape[3] == 1:
                batch = stack[i: i+batch_size, :, :, [0,0]].astype(stack.dtype)
            else:
                batch = stack[i: i+batch_size, :, :, channels].astype(stack.dtype)

            batch_filenames = filenames[i: i+batch_size].tolist()
            from .image_quality import filter_batch
            acquired = len(batch_filenames)
            batch, batch_filenames = filter_batch(batch, batch_filenames, settings)
            if timelapse and object_type in timelapse_objects:
                _say_excluded_frames(name, acquired, len(batch_filenames))

            if not settings['plot'] and not _mask_replay(settings):
                pending = _check_masks(
                    batch, batch_filenames, output_folder,
                    resume=settings.get('resume', False))
                if not (timelapse and object_type in timelapse_objects
                        and _series_must_restart(name, pending[1], batch_filenames)):
                    batch, batch_filenames = pending
            if batch.size == 0:
                continue
            
            batch = prepare_batch_for_segmentation(batch)
            batch_list = [batch[i] for i in range(batch.shape[0])]

            if timelapse:
                movie_path = os.path.join(_layout_project(src), 'movies')
                os.makedirs(movie_path, exist_ok=True)
                save_path = os.path.join(movie_path, f'timelapse_{object_type}_{name}.mp4')
                _npz_to_movie(batch, batch_filenames, save_path, fps=2)
                        
            output = _diameter_eval(model, batch_list,
                                site='mask', settings=settings,
                                object_type=object_type, field_ids=batch_filenames,
                                batch_size=batch_size,
                                normalize=False,
                                channel_axis=-1,
                                min_size=object_settings['min_size'],
                                diameter=object_settings['diameter'],
                                flow_threshold=flow_threshold,
                                cellprob_threshold=cellprob_threshold,
                                rescale=None,
                                resample=object_settings['resample'])
            
                        
            masks, flows, _, _, _ = parse_cellpose4_output(output)

            if timelapse:
                if settings['plot']:
                    plot_cellpose4_output(batch_list, masks, flows, cmap='inferno', figuresize=figuresize, nr=1, print_object_number=True)

                _save_object_counts_to_database(masks, object_type, batch_filenames, count_loc, added_string='_timelapse')
                if object_type in timelapse_objects:
                    if timelapse_mode == 'btrack':
                        if not timelapse_displacement is None:
                            radius = timelapse_displacement
                        else:
                            radius = 100

                        n_jobs = _tracking_workers(settings)

                        mask_stack = _btrack_track_cells(src=src,
                                                         name=name,
                                                         batch_filenames=batch_filenames,
                                                         object_type=object_type,
                                                         plot=settings['plot'],
                                                         save=settings['save'],
                                                         masks_3D=masks,
                                                         mode=timelapse_mode,
                                                         timelapse_remove_transient=timelapse_remove_transient,
                                                         radius=radius,
                                                         n_jobs=n_jobs,
                                                         batch_list=None,
                                                         optimizer_time_limit_s=120,
                                                         optimizer_mip_gap=0.01,
                                                         run_optimization=True,
                                                         max_objects_for_optimization=20000)
                    
                    if timelapse_mode == 'trackpy' or timelapse_mode == 'iou':
                        if timelapse_mode == 'iou':
                            track_by_iou = True
                        else:
                            track_by_iou = False
                        
                        mask_stack = _trackpy_track_cells(src=src,
                                                          name=name,
                                                          batch_filenames=batch_filenames,
                                                          object_type=object_type,
                                                          masks=masks,
                                                          timelapse_displacement=timelapse_displacement,
                                                          timelapse_memory=timelapse_memory,
                                                          timelapse_remove_transient=timelapse_remove_transient,
                                                          plot=settings['plot'],
                                                          save=settings['save'],
                                                          mode=timelapse_mode,
                                                          track_by_iou=track_by_iou)
                    if settings.get('timelapse_lineage'):
                        from .timelapse import _run_lineage_step
                        _run_lineage_step(src, name, object_type, timelapse_mode, settings,
                                          frame_sources=batch_filenames, label_stack=mask_stack,
                                          images=batch)
                    if settings.get('timelapse_division_analysis'):
                        from .division_analysis import _run_division_step
                        _run_division_step(src, name, object_type, timelapse_mode, settings,
                                           label_stack=mask_stack, images=batch)
                    if settings.get('timelapse_events'):
                        from .timelapse import _run_event_features_step
                        _run_event_features_step(src, name, object_type, mask_stack, batch, timelapse_mode, settings)
                else:
                    mask_stack = _masks_to_masks_stack(masks)
            else:
                _save_object_counts_to_database(masks, object_type, batch_filenames, count_loc, added_string='_before_filtration')
                if object_settings['merge'] and not settings['filter']:
                    mask_stack = _filter_cp_masks(masks=masks,
                                                flows=[flows],
                                                filter_size=False,
                                                filter_intensity=False,
                                                minimum_size=object_settings['minimum_size'],
                                                maximum_size=object_settings['maximum_size'],
                                                remove_border_objects=False,
                                                merge=object_settings['merge'],
                                                batch=batch,
                                                plot=settings['plot'],
                                                figuresize=figuresize)

                if settings['filter']:
                    mask_stack = _filter_cp_masks(masks=masks,
                                                flows=[flows],
                                                filter_size=object_settings['filter_size'],
                                                filter_intensity=object_settings['filter_intensity'],
                                                minimum_size=object_settings['minimum_size'],
                                                maximum_size=object_settings['maximum_size'],
                                                remove_border_objects=object_settings['remove_border_objects'],
                                                merge=object_settings['merge'],
                                                batch=batch,
                                                plot=settings['plot'],
                                                figuresize=figuresize,
                                                size_filter_inclusive=settings.get('size_filter_inclusive', True))
                    
                    _save_object_counts_to_database(mask_stack, object_type, batch_filenames, count_loc, added_string='_after_filtration')
                elif not object_settings['merge']:
                    mask_stack = _masks_to_masks_stack(masks)
        
            if not np.any(mask_stack):
                avg_num_objects_per_image, average_obj_size = 0, 0
            else:
                avg_num_objects_per_image, average_obj_size = _get_avg_object_size(mask_stack)
            
            average_count.append(avg_num_objects_per_image)
            average_sizes.append(average_obj_size) 
            overall_average_size = np.mean(average_sizes) if len(average_sizes) > 0 else 0
            overall_average_count = np.mean(average_count) if len(average_count) > 0 else 0
            print(f'Found {overall_average_count} {object_type}/FOV. average size: {overall_average_size:.3f} px2')

            if not timelapse:
                if settings['plot']:
                    print(f"plotting")
                    plot_cellpose4_output(batch_list, masks, flows, cmap='inferno', figuresize=figuresize, nr=batch_size)

            if settings['save']:
                field_shape = _field_shape_of(batch)
                mask_stack = [_as_uint16_mask(_mask_at_field_size(
                    mask, field_shape, object_type)) for mask in mask_stack]
                for mask_index, mask in enumerate(mask_stack):
                    output_filename = os.path.join(output_folder, batch_filenames[mask_index])
                    _write_mask(output_filename, mask)
                mask_stack = []
                batch_filenames = []

        gc.collect()
    if (timelapse and settings.get('timelapse_division_analysis')
            and settings.get('timelapse_division_prediction')):
        from .division_prediction import _predict_after_run

        _predict_after_run(src, object_type, settings['timelapse_mode'], settings)
    from .accelerator import empty_cache as _release_device_cache
    _release_device_cache(torch)
    _run_seg_qc(src, settings, object_type)
    return


def generate_organelle_masks_sam(src, settings, object_type):
    """Generate organelle masks using one of several morphology-aware strategies.

    Supported morphology modes and backends:

    - ``spots``: punctate structures (lipid droplets, vesicles, peroxisomes) via
      ``otsu``, ``adaptive``, ``log``, ``dog``, ``cellpose``.
    - ``network``: filamentous/reticular structures (mitochondria, microtubules,
      ER tubules) via ``otsu``, ``adaptive``, ``ridge``, ``hysteresis``,
      ``cellpose``, ``unet``.
    - ``irregular``: irregular-shaped organelles (Golgi, ER cisternae, lysosomes)
      via ``otsu``, ``adaptive``, ``cellpose``.
    - ``ring``: hollow/ring-shaped structures (endosomes, autophagosomes) via
      ``otsu``, ``adaptive``, ``dog``, ``log``, ``cellpose``.

    :param src: The ``masks`` folder: its ``.npz`` stacks, or the ``batch_plan.json`` the batches are built from in memory.
    :param settings: Configuration dict. Organelle-specific keys are prefixed
        with ``organelle_`` and are documented in ``_set_organelle_defaults``.
    :param object_type: Object label (typically ``'organelle'``); drives the
        output folder name ``<object_type>_mask_stack``.
    :returns: None. Masks are written as ``.npy`` files in
        ``<src>/<object_type>_mask_stack/``.
    """

    from .io import (_check_masks, _create_database, _get_avg_object_size,
                     _listdir_visible, _save_array_atomic,
                     _save_object_counts_to_database)
    from .settings import _set_organelle_defaults
    from .object_roles import organelle_settings_view
    from.plot import plot_organelle_output
    from .cancellation import checkpoint as cancellation_checkpoint

    gc.collect()

    from .run_journal import _resolved_parameters

    _resolved_parameters(settings)
    settings = organelle_settings_view(
        _set_organelle_defaults(settings), object_type)

    from .utils import _validated_intensity_bounds
    intensity_bounds = _validated_intensity_bounds(
        settings.get('organelle_min_intensity', 0),
        settings.get('organelle_max_intensity', 0))
    from .qt.mask_engine import filters_need_intensity, settings_filters
    slot_filters = settings_filters(settings, object_type)
    filter_by_raw_intensity = (any(value > 0 for value in intensity_bounds)
                               or filters_need_intensity(slot_filters))
    if object_type != 'organelle':
        settings['object_filters'] = {'organelle': slot_filters}
    settings['organelle_remove_border_objects'] = bool(
        settings.get('organelle_remove_border_objects', False)
        or settings.get('organelle_remove_border', False))

    _refuse_t_stack(settings, 'object.generate_organelle_masks_sam')

    morphology = settings['organelle_morphology']
    method = settings['organelle_method']

    organelle_channel = _organelle_channel_position(settings)

    _validate_organelle_settings(morphology, method)

    n_jobs = settings.get('n_jobs', 1)
    if n_jobs < 1:
        n_jobs = 1

    if settings['verbose']:
        import pandas as pd
        from IPython.display import display
        organ_keys = {k: v for k, v in settings.items() if k.startswith('organelle_')}
        df = pd.DataFrame(list(organ_keys.items()), columns=['setting_key', 'setting_value'])
        df['setting_value'] = df['setting_value'].apply(str)
        display(df)

    from ._mask_batches import _batch_paths as _planned_batch_paths

    paths = _planned_batch_paths(src, _listdir_visible)
    if not paths:
        print(f'No .npz files found in {src}')
        return

    count_loc = os.path.join(_layout_project(src), 'measurements', 'measurements.db')
    os.makedirs(os.path.dirname(count_loc), exist_ok=True)
    from .measurement_store import ensure_store
    ensure_store(count_loc)

    batch_size = settings['batch_size']
    average_sizes = []
    average_counts = []
    time_ls = []

    is_dl_method = method in ('cellpose', 'unet')
    dl_model = _organelle_model_setup(settings, object_type)

    classical_settings = _extract_classical_settings(settings)

    cell_mask_folder = None
    if settings.get('organelle_mask_within_cells', False):
        candidate = os.path.join(src, 'cell_mask_stack')
        if _mask_folder_exists(candidate):
            cell_mask_folder = candidate
            print(f'Per-cell masking enabled, using cell masks from {candidate}')
        else:
            print(f'Warning: organelle_mask_within_cells=True but no cell_mask_stack found at {candidate}')

    for file_index, path in enumerate(paths):
        cancellation_checkpoint()
        output_folder = os.path.join(os.path.dirname(path), f'{object_type}_mask_stack')
        _prepare_mask_folder(output_folder)

        with open_mask_batch(path, settings=settings) as data:
            stack = data['data']
            filenames = data['filenames']

        fields_skipped = 0
        fields_attempted = 0
        for i in range(0, stack.shape[0], batch_size):
            cancellation_checkpoint()
            start = time.time()
            batch = stack[i: i + batch_size]
            batch_filenames = filenames[i: i + batch_size].tolist()
            from .image_quality import filter_batch
            batch, batch_filenames = filter_batch(batch, batch_filenames, settings)
            if not settings.get('plot', False) and not _mask_replay(settings):
                offered = len(batch_filenames)
                batch, batch_filenames = _check_masks(
                    batch, batch_filenames, output_folder,
                    resume=settings.get('resume', False))
                fields_skipped += offered - len(batch_filenames)
            if batch.size == 0:
                continue
            fields_attempted += len(batch_filenames)

            img_batch = _organelle_input_batch(
                batch, settings, organelle_channel, batch_filenames, cell_mask_folder)

            _take_tile_batches()
            if method == 'cellpose':
                masks = _segment_cellpose_sam(
                    img_batch, batch_filenames, dl_model, settings, object_type, output_folder)
            elif method == 'unet':
                masks = _segment_unet(img_batch, dl_model, settings)
            else:
                masks = _segment_classical_parallel(
                    img_batch, classical_settings, n_jobs=n_jobs,
                )

            tiles = _take_tile_batches()
            if masks is None or len(masks) == 0:
                continue

            raw_images = None
            if filter_by_raw_intensity:
                inputs = [image if image.ndim == 3 else image[..., None]
                          for image in batch]
                raw_images = _raw_filter_images(
                    src, batch_filenames, inputs, masks,
                    settings['organelle_channel'])
            mask_stack = merge_split_filter_masks(
                masks, raw_images, settings, 'organelle', batch_filenames,
            )

            _save_object_counts_to_database(
                mask_stack, object_type, batch_filenames, count_loc, added_string='',
            )

            if not np.any(mask_stack):
                avg_count, avg_size = 0, 0
            else:
                avg_count, avg_size = _get_avg_object_size(mask_stack)

            average_counts.append(avg_count)
            average_sizes.append(avg_size)
            overall_avg_count = np.mean(average_counts)
            overall_avg_size = np.mean(average_sizes)

            stop = time.time()
            duration = stop - start
            time_ls.append(duration)

            print(
                f'Found {overall_avg_count:.1f} {object_type}/FOV, '
                f'average size: {overall_avg_size:.1f} px2 '
                f'[batch {file_index+1}/{len(paths)}, {duration:.1f}s, '
                f'n_jobs={n_jobs if not is_dl_method else "GPU"}]'
            )
            
            if settings.get('plot', False):
                plot_organelle_output(
                    img_batch[: len(mask_stack)],
                    mask_stack,
                    settings,
                    cmap='inferno',
                    figuresize=10,
                    nr=min(settings.get('examples_to_plot', 1), len(mask_stack)),
                    print_object_number=True,
                )

            if settings['save']:
                mask_stack = [_as_uint16_mask(mask) for mask in mask_stack]
                for mask_idx, mask in enumerate(mask_stack):
                    out_path = os.path.join(output_folder, batch_filenames[mask_idx])
                    _write_mask(out_path, mask)
                _record_field_tiles(_layout_project(src), batch_filenames,
                                    {object_type: tiles})
                mask_stack = []
                batch_filenames = []

            gc.collect()

        if fields_skipped and not fields_attempted:
            print(f'All files in {os.path.basename(path)} already processed. '
                  f'Skipping.')
        elif fields_skipped:
            print(f'{fields_skipped} of {int(stack.shape[0])} files in '
                  f'{os.path.basename(path)} already processed. Skipping those.')

    from .accelerator import empty_cache as _release_device_cache
    _release_device_cache(torch)
    _run_seg_qc(src, settings, object_type)
    return

def _validate_organelle_settings(morphology, method):
    """Raise early on invalid morphology / method combinations."""
    valid_morphologies = ('spots', 'network', 'irregular', 'ring')
    if morphology not in valid_morphologies:
        raise ValueError(
            f"organelle_morphology must be one of {valid_morphologies}, got '{morphology}'"
        )

    method_map = {
        'spots': ('otsu', 'adaptive', 'log', 'dog', 'cellpose'),
        'network': ('otsu', 'adaptive', 'ridge', 'hysteresis', 'cellpose', 'unet'),
        'irregular': ('otsu', 'adaptive', 'cellpose'),
        'ring': ('otsu', 'adaptive', 'dog', 'log', 'cellpose'),
    }
    valid_methods = method_map[morphology]
    if method not in valid_methods:
        raise ValueError(
            f"For morphology='{morphology}', method must be one of {valid_methods}, got '{method}'"
        )


def _build_object_settings(settings):
    """Build an object_settings dict expected by _choose_model / cellpose eval."""
    return {
        'model_name': settings['organelle_model_name'],
        'diameter': settings['organelle_diameter'],
        'minimum_size': settings['organelle_min_area'],
        'maximum_size': settings['organelle_max_area'],
        'resample': settings['organelle_resample'],
        'filter_size': False,
        'filter_intensity': False,
        'remove_border_objects': settings['organelle_remove_border'],
        'merge': False,
    }


def _extract_classical_settings(settings):
    """Return a pickle-safe subset of ``settings`` for classical segmentation workers."""
    keys = [
        'organelle_morphology', 'organelle_method',
        'organelle_min_area', 'organelle_max_area',
        'organelle_tophat_radius', 'organelle_watershed_spots',
        'organelle_log_min_sigma', 'organelle_log_max_sigma',
        'organelle_log_num_sigma', 'organelle_log_threshold',
        'organelle_dog_sigma_low', 'organelle_dog_sigma_high',
        'organelle_ridge_sigmas', 'organelle_ridge_filter',
        'organelle_skeletonize', 'organelle_network_threshold',
        'organelle_hysteresis_low', 'organelle_hysteresis_high',
        'organelle_adaptive_block_size', 'organelle_adaptive_offset',
        'organelle_morph_radius', 'organelle_fill_holes',
        'organelle_ring_sigma_inner', 'organelle_ring_sigma_outer',
        'organelle_ring_min_prominence', 'organelle_ring_fill_method',
    ]
    return {k: settings[k] for k in keys if k in settings}



def _preprocess_batch(img_batch, settings):
    """Apply optional rolling-ball and/or CLAHE preprocessing to an (N,H,W) batch."""
    do_rolling_ball = settings.get('organelle_rolling_ball', False)
    do_clahe = settings.get('organelle_clahe', False)

    if not do_rolling_ball and not do_clahe:
        return img_batch

    out = img_batch.copy()

    for idx in range(out.shape[0]):
        img = out[idx]

        if do_rolling_ball:
            radius = settings.get('organelle_rolling_ball_radius', 50)
            bg = rolling_ball(img, radius=radius)
            img = img - bg
            img = np.clip(img, 0, None)

        if do_clahe:
            clip_limit = settings.get('organelle_clahe_clip_limit', 0.01)
            pmin, pmax = np.percentile(img, (0.5, 99.5))
            if pmax - pmin > 0:
                img_norm = np.clip((img - pmin) / (pmax - pmin), 0, 1)
            else:
                img_norm = np.zeros_like(img)
            img = equalize_adapthist(img_norm, clip_limit=clip_limit).astype(np.float32)

        out[idx] = img

    return out


def _apply_cell_mask(img_batch, batch_filenames, cell_mask_folder):
    """Zero out pixels outside cell boundaries for per-cell organelle detection.

    A field without a cell mask is named in a warning and segmented whole.
    """
    out = img_batch.copy()
    for idx, fn in enumerate(batch_filenames):
        cell_mask_path = os.path.join(cell_mask_folder, fn)
        if _mask_exists(cell_mask_path):
            cell_mask = _read_mask(cell_mask_path)
            out[idx][cell_mask == 0] = 0
        else:
            cell_mask_path_npy = cell_mask_path if cell_mask_path.endswith('.npy') else cell_mask_path + '.npy'
            if _mask_exists(cell_mask_path_npy):
                cell_mask = _read_mask(cell_mask_path_npy)
                out[idx][cell_mask == 0] = 0
            else:
                print(f'Warning: {fn} has no cell mask in {cell_mask_folder}; its '
                      f'organelles are segmented over the whole field.')
    return out



def _load_unet_model(settings):
    """Load a user-provided U-Net model from a .pt / .pth file."""
    model_path = settings.get('organelle_unet_model_path')
    if model_path is None or not os.path.exists(model_path):
        raise ValueError(
            f"organelle_unet_model_path must point to a valid .pt/.pth file, "
            f"got '{model_path}'"
        )
    device = accelerator.torch_device()
    model = torch.load(model_path, map_location=device, weights_only=False)
    model.eval()
    return model



def _segment_cellpose(batch, batch_filenames, model, settings, object_type, output_folder):
    """Run Cellpose on a batch and return a list of 2-D label arrays."""
    from .utils import prepare_batch_for_segmentation
    from .io import _check_masks
    from .spacr_cellpose import parse_cellpose4_output

    _extract = sorted({c for c in (settings.get('nucleus_channel'),
                                     settings.get('cell_channel'),
                                     settings.get('pathogen_channel'),
                                     settings.get('organelle_channel'))
                          if c is not None})
    _remap = {orig: new for new, orig in enumerate(_extract)}
    organelle_ch = settings['organelle_channel']
    if organelle_ch is None:
        organelle_ch = 0
    else:
        organelle_ch = _remap.get(organelle_ch, organelle_ch)

    if batch.ndim == 4:
        organelle_ch = min(organelle_ch, batch.shape[3] - 1)
        ch0 = batch[:, :, :, organelle_ch: organelle_ch + 1]
        nuc_ch = settings.get('nucleus_channel')
        nuc_ch = _remap.get(nuc_ch, nuc_ch) if nuc_ch is not None else None
        if nuc_ch is not None and nuc_ch < batch.shape[3]:
            ch1 = batch[:, :, :, nuc_ch: nuc_ch + 1]
        else:
            ch1 = ch0
        cp_batch = np.concatenate([ch0, ch1], axis=-1).astype(batch.dtype)
    else:
        cp_batch = np.stack([batch, batch], axis=-1).astype(batch.dtype)

    if not settings.get('plot', False) and not _mask_replay(settings):
        cp_batch, batch_filenames = _check_masks(
            cp_batch, batch_filenames, output_folder,
            resume=settings.get('resume', False))
    if cp_batch.size == 0:
        return None

    cp_batch = prepare_batch_for_segmentation(cp_batch)
    batch_list = [cp_batch[j] for j in range(cp_batch.shape[0])]

    output = _diameter_eval(
        model, batch_list, site='mask_organelle', settings=settings,
        object_type=object_type, field_ids=batch_filenames,
        batch_size=settings['batch_size'],
        normalize=False,
        channel_axis=-1,
        diameter=settings['organelle_diameter'],
        flow_threshold=settings['organelle_flow_threshold'],
        cellprob_threshold=settings['organelle_cellprob_threshold'],
        rescale=None,
        resample=settings['organelle_resample'],
    )

    masks, flows, _, _, _ = parse_cellpose4_output(output)
    return masks

def _segment_cellpose_sam(batch, batch_filenames, model, settings, object_type, output_folder):
    """Run Cellpose-SAM on a batch and return a list of 2-D label arrays."""
    from .utils import prepare_batch_for_segmentation
    from .io import _check_masks
    from .spacr_cellpose import parse_cellpose4_output

    if object_type == 'nucleus':
        selected_channels = [settings.get('nucleus_channel')]
    elif object_type == 'cell':
        selected_channels = [settings.get('cell_channel'), settings.get('nucleus_channel')]
    elif object_type == 'pathogen':
        selected_channels = [settings.get('pathogen_channel')]
    else:
        from .object_roles import ORGANELLE_ROLES
        if object_type not in ORGANELLE_ROLES:
            raise ValueError(f"Unsupported object_type: {object_type}")
        selected_channels = [settings.get('organelle_channel')]

    selected_channels = [ch for ch in selected_channels if ch is not None]

    if len(selected_channels) == 0:
        raise ValueError(f"No valid channels defined for object_type '{object_type}'.")

    if batch.ndim == 4:
        max_ch = batch.shape[3]
        selected_channels = [ch for ch in selected_channels if ch < max_ch]

        if len(selected_channels) == 0:
            raise ValueError(
                f"Selected channels for object_type '{object_type}' are out of bounds for batch with {max_ch} channels."
            )

        cp_batch = batch[:, :, :, selected_channels].astype(batch.dtype)

    elif batch.ndim == 3:
        cp_batch = batch[:, :, :, np.newaxis].astype(batch.dtype)

    else:
        raise ValueError(f"Expected batch with ndim 3 or 4, got ndim={batch.ndim}")

    if not settings.get('plot', False) and not _mask_replay(settings):
        cp_batch, batch_filenames = _check_masks(
            cp_batch, batch_filenames, output_folder,
            resume=settings.get('resume', False))
    if cp_batch.size == 0:
        return None

    cp_batch = prepare_batch_for_segmentation(cp_batch)
    batch_list = [cp_batch[j] for j in range(cp_batch.shape[0])]

    output = _diameter_eval(
        model, batch_list, site='mask_organelle', settings=settings,
        object_type=object_type, field_ids=batch_filenames,
        batch_size=_eval_tile_batch(settings, len(batch_list)),
        **_organelle_eval_options(settings, object_type)
    )

    masks, flows, _, _, _ = parse_cellpose4_output(output)
    return masks



def _segment_unet(img_batch, model, settings):
    """Run a user-provided U-Net for semantic segmentation of network organelles.

    Expects a model that accepts ``(B, 1, H, W)`` and outputs
    ``(B, 1, H, W)`` logits; returns a list of 2-D integer label arrays.
    """
    device = next(model.parameters()).device
    threshold = settings.get('organelle_unet_threshold', 0.5)
    do_skeleton = settings.get('organelle_skeletonize', False)

    masks = []
    with torch.no_grad():
        for idx in range(img_batch.shape[0]):
            img = img_batch[idx]
            mean, std = img.mean(), img.std()
            if std > 0:
                img_norm = (img - mean) / std
            else:
                img_norm = np.zeros_like(img)

            tensor = torch.from_numpy(img_norm[None, None]).float().to(device)
            pred = model(tensor)

            if pred.shape[1] > 1:
                pred = pred[:, 0:1, :, :]

            pred = pred.sigmoid().cpu().numpy()[0, 0]
            binary = pred > threshold

            binary = _remove_objects_smaller_than(
                binary, settings['organelle_min_area'])

            if do_skeleton:
                skeleton = skeletonize(binary)
                skeleton = dilation(skeleton, disk(1))
                masks.append(sk_label(skeleton))
            else:
                masks.append(sk_label(binary))

    return masks



def _segment_classical_parallel(img_batch, classical_settings, n_jobs=1):
    """Segment a batch using classical methods, sequential or via ``Pool``."""
    n_images = img_batch.shape[0]

    if n_jobs == 1 or n_images == 1:
        return [_segment_single_image(img_batch[idx], classical_settings)
                for idx in range(n_images)]

    effective_jobs = min(n_jobs, n_images, cpu_count())
    from .resource_log import _guard_workers
    effective_jobs = _guard_workers('classical_masks', effective_jobs,
                                    int(img_batch[0].nbytes))

    worker_fn = partial(_segment_single_image, settings=classical_settings)
    image_list = [img_batch[idx] for idx in range(n_images)]

    with Pool(processes=effective_jobs) as pool:
        masks = pool.map(worker_fn, image_list)

    return masks


def _segment_single_image(img, settings):
    """Dispatch a 2-D image to the morphology-specific segmentation routine."""
    morphology = settings['organelle_morphology']
    method = settings['organelle_method']

    if morphology == 'spots':
        return _segment_spots(img, method, settings)
    elif morphology == 'network':
        return _segment_network(img, method, settings)
    elif morphology == 'irregular':
        return _segment_irregular(img, method, settings)
    elif morphology == 'ring':
        return _segment_ring(img, method, settings)
    else:
        raise ValueError(f"Unknown morphology: {morphology}")



def _segment_spots(img, method, settings):
    """Segment punctate/spot-like organelles via ``otsu``, ``adaptive``, ``log`` or ``dog``."""
    tophat_radius = settings['organelle_tophat_radius']
    use_watershed = settings['organelle_watershed_spots']

    if method == 'log':
        return _spots_log(img, settings, use_watershed)
    elif method == 'dog':
        return _spots_dog(img, settings, use_watershed)

    filtered = white_tophat(img, disk(tophat_radius))

    if method == 'otsu':
        thresh_val = threshold_otsu(filtered)
        binary = filtered > thresh_val
    elif method == 'adaptive':
        block = settings['organelle_adaptive_block_size']
        offset = settings['organelle_adaptive_offset']
        local_thresh = threshold_local(filtered, block_size=block, offset=offset)
        binary = filtered > local_thresh
    else:
        raise ValueError(f"Unsupported spot method: {method}")

    binary = opening(binary, disk(1))
    binary = _remove_objects_smaller_than(
        binary, settings['organelle_min_area'])

    if use_watershed:
        labeled = _watershed_split(binary, filtered)
    else:
        labeled = sk_label(binary)

    return labeled


def _spots_log(img, settings, use_watershed):
    """LoG blob detection -> marker-seeded watershed."""
    min_s = settings['organelle_log_min_sigma']
    max_s = settings['organelle_log_max_sigma']
    num_s = settings['organelle_log_num_sigma']
    thresh = settings['organelle_log_threshold']

    from .ops_large_sites import normalize_site

    img_norm = normalize_site(img)

    blobs = blob_log(img_norm, min_sigma=min_s, max_sigma=max_s,
                     num_sigma=num_s, threshold=thresh)

    if len(blobs) == 0:
        return np.zeros(img.shape, dtype=np.int32)

    return _blobs_to_labels(blobs, img_norm, use_watershed)


def _spots_dog(img, settings, use_watershed):
    """DoG blob detection followed by an optional marker-seeded watershed."""
    sigma_low = settings.get('organelle_dog_sigma_low', 1.0)
    sigma_high = settings.get('organelle_dog_sigma_high', 3.0)
    thresh = settings['organelle_log_threshold']

    from .ops_large_sites import normalize_site

    img_norm = normalize_site(img)

    blobs = blob_dog(img_norm, min_sigma=sigma_low, max_sigma=sigma_high,
                     threshold=thresh)

    if len(blobs) == 0:
        return np.zeros(img.shape, dtype=np.int32)

    return _blobs_to_labels(blobs, img_norm, use_watershed)


def _blobs_to_labels(blobs, img_norm, use_watershed):
    """Convert ``(y, x, sigma)`` blob coordinates to a 2-D label image.

    Without the watershed each blob is painted as a disc of radius
    ``sigma * sqrt(2)``. With it, each blob is grown from its centre over the
    smoothed image and kept where it stands at least half as high above the
    local background (a white top-hat a few blob radii wide) as its own
    centre does, so a spot is outlined at half maximum. Until 2026-09-26 the
    watershed was bounded only by the image's 20th intensity percentile, so
    every spot flooded out to meet its neighbours and a field of lipid
    droplets became a mosaic tiling most of the image.
    """
    shape = img_norm.shape
    markers = np.zeros(shape, dtype=np.int32)
    for i, (y, x, sigma) in enumerate(blobs, start=1):
        y, x = int(round(y)), int(round(x))
        if 0 <= y < shape[0] and 0 <= x < shape[1]:
            markers[y, x] = i

    if not use_watershed:
        labeled = np.zeros(shape, dtype=np.int32)
        for i, (y, x, sigma) in enumerate(blobs, start=1):
            rr, cc = _circle_coords(int(round(y)), int(round(x)),
                                    max(int(round(sigma * np.sqrt(2))), 1),
                                    shape)
            labeled[rr, cc] = i
        return labeled

    smooth = gaussian(img_norm, sigma=1)
    largest = max(float(np.max(blobs[:, 2])), 1.0)
    radius = max(3, int(np.ceil(3 * largest * np.sqrt(2))))
    foreground = white_tophat(smooth, disk(radius))
    labeled = watershed(-smooth, markers,
                        mask=(foreground > 0) | (markers > 0))
    seed_height = np.zeros(len(blobs) + 1, dtype=np.float64)
    seeded = markers > 0
    seed_height[markers[seeded]] = foreground[seeded]
    labeled[foreground < 0.5 * seed_height[labeled]] = 0
    labeled[seeded] = markers[seeded]
    pieces = sk_label(labeled, background=0, connectivity=1)
    labeled[~np.isin(pieces, np.unique(pieces[seeded]))] = 0
    return labeled.astype(np.int32)


def _circle_coords(cy, cx, radius, shape):
    """Return (row, col) arrays for a filled circle clipped to shape."""
    yy, xx = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    circle = yy ** 2 + xx ** 2 <= radius ** 2
    rows = np.clip(cy + np.where(circle)[0] - radius, 0, shape[0] - 1)
    cols = np.clip(cx + np.where(circle)[1] - radius, 0, shape[1] - 1)
    return rows, cols



def _segment_network(img, method, settings):
    """Segment filamentous/reticular organelles via ``otsu``, ``adaptive``, ``ridge`` or ``hysteresis``."""
    if method == 'ridge':
        return _network_ridge(img, settings)
    elif method == 'hysteresis':
        return _network_hysteresis(img, settings)

    smooth = gaussian(img, sigma=1)

    if method == 'otsu':
        thresh_val = threshold_otsu(smooth)
        binary = smooth > thresh_val
    elif method == 'adaptive':
        block = settings['organelle_adaptive_block_size']
        offset = settings['organelle_adaptive_offset']
        local_thresh = threshold_local(smooth, block_size=block, offset=offset)
        binary = smooth > local_thresh
    else:
        raise ValueError(f"Unsupported network method: {method}")

    morph_r = max(settings['organelle_morph_radius'] // 2, 1)
    binary = closing(binary, disk(morph_r))
    binary = _remove_objects_smaller_than(
        binary, settings['organelle_min_area'])

    if settings['organelle_skeletonize']:
        skeleton = skeletonize(binary)
        skeleton = dilation(skeleton, disk(1))
        return sk_label(skeleton)

    return sk_label(binary)


def _network_ridge(img, settings):
    """Apply a ridge (tubeness) filter then threshold."""
    sigmas = settings['organelle_ridge_sigmas']
    filter_name = settings['organelle_ridge_filter']
    thresh_method = settings['organelle_network_threshold']

    from .ops_large_sites import normalize_site

    img_norm = normalize_site(img)

    ridge_filters = {
        'frangi': frangi,
        'sato': sato,
        'meijering': meijering,
    }
    if filter_name not in ridge_filters:
        raise ValueError(
            f"organelle_ridge_filter must be one of {list(ridge_filters.keys())}, "
            f"got '{filter_name}'"
        )

    enhanced = ridge_filters[filter_name](img_norm, sigmas=sigmas, black_ridges=False)

    if thresh_method == 'otsu':
        t = threshold_otsu(enhanced)
        binary = enhanced > t
    elif thresh_method == 'adaptive':
        block = settings['organelle_adaptive_block_size']
        offset = settings['organelle_adaptive_offset']
        local_t = threshold_local(enhanced, block_size=block, offset=offset)
        binary = enhanced > local_t
    else:
        t = threshold_otsu(enhanced)
        binary = enhanced > t

    binary = closing(binary, disk(1))
    binary = _remove_objects_smaller_than(
        binary, settings['organelle_min_area'])

    if settings['organelle_skeletonize']:
        skeleton = skeletonize(binary)
        skeleton = dilation(skeleton, disk(1))
        return sk_label(skeleton)

    return sk_label(binary)


def _network_hysteresis(img, settings):
    """Dual-threshold hysteresis segmentation for network organelles.

    Values <1.0 for ``organelle_hysteresis_low`` / ``_high`` are interpreted as
    percentiles of the image; otherwise as absolute intensities.
    """
    low = settings['organelle_hysteresis_low']
    high = settings['organelle_hysteresis_high']

    smooth = gaussian(img, sigma=1)

    if low < 1.0:
        low = np.percentile(smooth, low * 100)
    if high < 1.0:
        high = np.percentile(smooth, high * 100)

    binary = apply_hysteresis_threshold(smooth, low, high)

    morph_r = max(settings['organelle_morph_radius'] // 2, 1)
    binary = closing(binary, disk(morph_r))
    binary = _remove_objects_smaller_than(
        binary, settings['organelle_min_area'])

    if settings['organelle_skeletonize']:
        skeleton = skeletonize(binary)
        skeleton = dilation(skeleton, disk(1))
        return sk_label(skeleton)

    return sk_label(binary)



def _segment_irregular(img, method, settings):
    """Segment irregular organelles (Golgi, ER cisternae, lysosomes) via ``otsu`` or ``adaptive``."""
    morph_r = settings['organelle_morph_radius']
    fill_area = settings['organelle_fill_holes']

    smooth = gaussian(img, sigma=max(morph_r / 2, 1))

    if method == 'otsu':
        thresh_val = threshold_otsu(smooth)
        binary = smooth > thresh_val
    elif method == 'adaptive':
        block = settings['organelle_adaptive_block_size']
        offset = settings['organelle_adaptive_offset']
        local_thresh = threshold_local(smooth, block_size=block, offset=offset)
        binary = smooth > local_thresh
    else:
        raise ValueError(f"Unsupported irregular method: {method}")

    selem = disk(morph_r)
    binary = closing(binary, selem)
    binary = opening(binary, selem)

    if fill_area > 0:
        binary = _fill_holes_smaller_than(binary, fill_area)

    binary = _remove_objects_smaller_than(
        binary, settings['organelle_min_area'])

    labeled = _watershed_split(binary, smooth)
    return labeled



def _segment_ring(img, method, settings):
    """Segment hollow/ring-shaped organelles by DoG edge enhancement + fill + shape filter.

    Uses ``organelle_ring_sigma_inner`` / ``_outer`` for DoG scales,
    ``organelle_ring_min_prominence`` to discard non-ring objects, and
    ``organelle_ring_fill_method`` (``'flood'`` or ``'convex'``) for the fill step.
    """
    sigma_inner = settings.get('organelle_ring_sigma_inner', 1.0)
    sigma_outer = settings.get('organelle_ring_sigma_outer', 3.0)
    min_prominence = settings.get('organelle_ring_min_prominence', 0.1)
    fill_method = settings.get('organelle_ring_fill_method', 'flood')

    from .ops_large_sites import normalize_site

    img_norm = normalize_site(img)
    enhanced = np.abs(difference_of_gaussians(img_norm, sigma_inner, sigma_outer))

    if method == 'otsu':
        thresh_val = threshold_otsu(enhanced)
        binary_edges = enhanced > thresh_val
    elif method == 'adaptive':
        block = settings['organelle_adaptive_block_size']
        offset = settings['organelle_adaptive_offset']
        local_thresh = threshold_local(enhanced, block_size=block, offset=offset)
        binary_edges = enhanced > local_thresh
    elif method == 'log':
        blobs = blob_log(img_norm,
                         min_sigma=settings['organelle_log_min_sigma'],
                         max_sigma=settings['organelle_log_max_sigma'],
                         num_sigma=settings['organelle_log_num_sigma'],
                         threshold=settings['organelle_log_threshold'])
        if len(blobs) == 0:
            return np.zeros(img.shape, dtype=np.int32)
        thresh_val = threshold_otsu(enhanced)
        binary_edges = enhanced > thresh_val
    elif method == 'dog':
        thresh_val = threshold_otsu(enhanced)
        binary_edges = enhanced > thresh_val
    else:
        raise ValueError(f"Unsupported ring method: {method}")

    binary_edges = closing(binary_edges, disk(1))
    binary_edges = _remove_objects_smaller_than(
        binary_edges, max(settings['organelle_min_area'] // 4, 3))

    if fill_method == 'flood':
        filled = _fill_rings_flood(binary_edges)
    elif fill_method == 'convex':
        filled = _fill_rings_convex(binary_edges)
    else:
        filled = _fill_rings_flood(binary_edges)

    labeled = sk_label(filled)
    labeled = _filter_non_rings(labeled, binary_edges, img_norm, min_prominence)

    return labeled


def _fill_rings_flood(binary_edges):
    """Fill ring interiors by treating non-border background components as interiors."""
    inverted = ~binary_edges
    labeled_bg = sk_label(inverted)

    border_labels = set()
    border_labels.update(labeled_bg[0, :].ravel())
    border_labels.update(labeled_bg[-1, :].ravel())
    border_labels.update(labeled_bg[:, 0].ravel())
    border_labels.update(labeled_bg[:, -1].ravel())

    filled = binary_edges.copy()
    for region in regionprops(labeled_bg):
        if region.label not in border_labels:
            filled[labeled_bg == region.label] = True

    return filled


def _fill_rings_convex(binary_edges):
    """Fill rings using the convex hull of each connected edge component."""
    from skimage.morphology import convex_hull_image

    labeled_edges = sk_label(binary_edges)
    filled = np.zeros_like(binary_edges)

    for region in regionprops(labeled_edges):
        minr, minc, maxr, maxc = region.bbox
        component = labeled_edges[minr:maxr, minc:maxc] == region.label
        hull = convex_hull_image(component)
        filled[minr:maxr, minc:maxc] |= hull

    return filled


def _filter_non_rings(labeled, binary_edges, img_norm, min_prominence):
    """Drop objects whose boundary-vs-interior contrast falls below ``min_prominence``."""
    props = regionprops(labeled, intensity_image=img_norm)
    output = labeled.copy()

    for prop in props:
        mask = labeled == prop.label
        edge_mask = mask & binary_edges
        interior_mask = mask & ~binary_edges

        if np.sum(edge_mask) == 0 or np.sum(interior_mask) == 0:
            edge_ratio = np.sum(edge_mask) / max(np.sum(mask), 1)
            if edge_ratio < 0.3:
                output[mask] = 0
            continue

        mean_edge = img_norm[edge_mask].mean()
        mean_interior = img_norm[interior_mask].mean()
        object_mean = img_norm[mask].mean()

        if object_mean > 0:
            prominence = abs(mean_edge - mean_interior) / object_mean
        else:
            prominence = 0

        if prominence < min_prominence:
            output[mask] = 0

    return sk_label(output > 0)



def _otsu_threshold(image):
    """Otsu's threshold of an image's finite values, the one classical threshold of spaCR.

    The SBS cell watershed of item 1025 (alpha) takes its foreground
    threshold here when ``ops_sbs_cell_threshold`` is empty, so every
    module that splits an image into foreground and background by Otsu
    reads the same number.

    :param image: any array of intensities.
    :returns: the threshold as a float, or the single value of a flat image.
    """
    values = np.asarray(image, dtype=np.float64).ravel()
    values = values[np.isfinite(values)]
    if values.size == 0:
        return 0.0
    if np.ptp(values) == 0:
        return float(values[0])
    return float(threshold_otsu(values))


def _seeded_watershed(elevation, markers, mask=None):
    """Flood ``elevation`` from labelled ``markers`` inside ``mask``: the one watershed of spaCR.

    :param elevation: the surface flooded, lowest first.
    :param markers: integer seeds; each grows into one region of its label.
    :param mask: pixels that may be flooded (all when None).
    :returns: the labelled regions, ``skimage.segmentation.watershed``'s result.
    """
    return watershed(elevation, markers, mask=mask)


def _watershed_split(binary, intensity):
    """Marker-controlled watershed on a binary mask using distance-transform peaks."""
    distance = distance_transform_edt(binary)
    coords = peak_local_max(distance, min_distance=5, labels=binary)
    if len(coords) == 0:
        return sk_label(binary)
    markers = np.zeros(binary.shape, dtype=np.int32)
    for i, (r, c) in enumerate(coords, start=1):
        markers[r, c] = i
    return _seeded_watershed(-distance, markers, mask=binary)
