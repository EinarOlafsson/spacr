"""Overlap public Cellpose tracing calls within one resident image batch."""

import threading
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from importlib import metadata

import numpy as np


#: Cellpose releases whose single-image split call (``eval`` with
#: ``compute_masks=False``, then ``dynamics.resize_and_compute_masks``) was
#: read against the combined two-dimensional ``eval``: same normalisation and
#: network call, flows resampled to the input, ``niter`` = 200 / (30 /
#: diameter), ``min_size`` and the thresholds passed through, no resize for a
#: resampled flow (item 1069 checked 4.2.1.1).
_SPLIT_VERIFIED = ('4.0.9', '4.2.1.1')


def _trace_api(versions):
    """The public model type, eval and tracing function, when the release is in ``versions``."""
    try:
        if metadata.version('cellpose') not in versions:
            return None
        from cellpose import dynamics, models
    except (ImportError, metadata.PackageNotFoundError):
        return None
    return (models.CellposeModel, models.CellposeModel.eval,
            dynamics.resize_and_compute_masks)


@lru_cache(maxsize=1)
def _public_trace_api():
    """Return the public API whose split-call contract has been verified for image lists.

    The list overlap uses the same split call as the single-image path, so it
    shares one release list, :data:`_SPLIT_VERIFIED`. Item 1069 checked
    Cellpose 4.2.1.1 on the GPU: list eval and the overlap gave byte-identical
    masks on CP186A nucleus and cell crops (diameter None and 30, one odd
    shape). Other releases keep the combined eval call until checked.

    :returns: model type, original eval and public tracing function, or None.
    """
    return _trace_api(_SPLIT_VERIFIED)


@lru_cache(maxsize=1)
def _single_trace_api():
    """The public API whose single-image split call is verified (:data:`_SPLIT_VERIFIED`).

    :returns: model type, original eval and public tracing function, or None.
    """
    return _trace_api(_SPLIT_VERIFIED)


def _can_overlap(model, images, keywords):
    """Whether this call has the verified independent two-dimensional contract.

    :param model: the in-process segmentation model.
    :param images: the complete resident batch supplied to eval.
    :param keywords: the unchanged public eval options.
    :returns: True only for supported CUDA models and flat image lists.
    """
    if (getattr(getattr(model, 'device', None), 'type', None) != 'cuda'
            or not isinstance(images, list) or len(images) < 2
            or keywords.get('normalize', True) is not False
            or keywords.get('channel_axis') != -1
            or keywords.get('do_3D', False)
            or keywords.get('stitch_threshold', 0) != 0
            or keywords.get('z_axis') is not None
            or not keywords.get('compute_masks', True)
            or keywords.get('channels') is not None):
        return False
    if any(not isinstance(image, np.ndarray) or image.ndim != 3
           or min(image.shape[:2]) < 2 or image.shape[-1] < 1
           for image in images):
        return False
    diameter = keywords.get('diameter')
    if diameter is not None:
        if (isinstance(diameter, (bool, np.bool_))
                or not np.isscalar(diameter)):
            return False
        try:
            if not np.isfinite(float(diameter)) or float(diameter) <= 0:
                return False
        except (TypeError, ValueError):
            return False
    api = _public_trace_api()
    return (api is not None and type(model) is api[0]
            and getattr(model.eval, '__func__', None) is api[1])


def _trace_mask(flow, shape, keywords, device, stream, api=None):
    """Construct one mask with the verified public Cellpose tracing call.

    The network has already returned NumPy flows, so the tracing stream has
    no dependency on model tensors or the network stream. Its result is a
    host mask before the future completes.

    :param flow: public eval flow tuple for one image.
    :param shape: original image height and width.
    :param keywords: unchanged public eval options.
    :param device: the same device used by the combined eval path.
    :param stream: independent CUDA stream used only for tracing.
    :param api: the verified API tuple; :func:`_public_trace_api` when None.
    :returns: the mask returned by public Cellpose dynamics.
    """
    import torch

    diameter = keywords.get('diameter')
    scale = 1.0 if diameter is None else 30.0 / diameter
    niter = keywords.get('niter')
    if niter is None or niter == 0:
        niter = int(200 / scale)
    resize = None if tuple(flow[2].shape) == tuple(shape) else list(shape)
    with torch.cuda.stream(stream):
        return (api or _public_trace_api())[2](
            flow[1], flow[2], niter=niter,
            cellprob_threshold=keywords.get('cellprob_threshold', 0.0),
            flow_threshold=keywords.get('flow_threshold', 0.4),
            min_size=keywords.get('min_size', 15),
            max_size_fraction=keywords.get('max_size_fraction', 0.4),
            resize=resize, device=device)


def _overlap_images(images, evaluate, trace, checkpoint):
    """Keep one tracing future in flight while evaluating the next image.

    Work remains inside the caller-owned batch: no second batch is loaded.
    Results preserve input order, and the executor drains before any error
    reaches the governor, so a retry cannot overlap abandoned work.

    :param images: images already resident in the current batch.
    :param evaluate: public network-and-flow call for one image.
    :param trace: public tracing call taking flows and image shape.
    :param checkpoint: cancellation check before each network call.
    :returns: masks, per-image flows and styles in public list-eval order.
    """
    masks, flows, styles = [], [], []
    pending = None
    with ThreadPoolExecutor(max_workers=1) as executor:
        for image in images:
            checkpoint()
            _empty, flow, style = evaluate(image)
            if pending is not None:
                masks.append(pending.result())
            flows.append(flow)
            styles.append(style)
            pending = executor.submit(trace, flow, image.shape[:2])
        if pending is not None:
            masks.append(pending.result())
    return masks, flows, styles


def _overlap_eval(model, images, **keywords):
    """Evaluate a supported batch with independent public tracing calls.

    The governor owns the model and retries the complete call. CPU fallback,
    unsupported versions, other backends and volumetric calls keep the
    combined public eval path. Cellpose functions and module attributes are
    never replaced.

    :param model: the original Cellpose model governed by the caller.
    :param images: one complete resident batch.
    :param keywords: unchanged public eval options, including tile batch size.
    :returns: the ordinary public masks, flows and styles tuple.
    """
    if not _can_overlap(model, images, keywords):
        return model.eval(images, **keywords)
    import torch
    from .cancellation import checkpoint

    stream = torch.cuda.Stream(device=model.device)
    network_options = {**keywords, 'compute_masks': False}

    def evaluate(image):
        """Return flows from the original public eval on one image."""
        return model.eval(image, **network_options)

    def trace(flow, shape):
        """Trace one image on its independent stream using public dynamics."""
        return _trace_mask(flow, shape, keywords, model.device, stream)

    return _overlap_images(images, evaluate, trace, checkpoint)


def _can_defer(model, image, keywords):
    """Whether one single-image eval may be split into network and deferred tracing.

    The checked contract (:data:`_SPLIT_VERIFIED`): an in-process Cellpose
    model on a CUDA device, one two-dimensional image (or channel-last with
    ``channel_axis=-1``), resampled flows, no 3D or stitching, masks wanted,
    no legacy ``channels`` and a scalar diameter or None.

    :param model: the in-process segmentation model.
    :param image: one image.
    :param keywords: the unchanged public eval options.
    :returns: True only for the checked contract.
    """
    if (getattr(getattr(model, 'device', None), 'type', None) != 'cuda'
            or not isinstance(image, np.ndarray)
            or keywords.get('do_3D', False)
            or keywords.get('stitch_threshold', 0) != 0
            or keywords.get('z_axis') is not None
            or not keywords.get('compute_masks', True)
            or keywords.get('resample', True) is not True
            or keywords.get('channels') is not None):
        return False
    if image.ndim == 3:
        if keywords.get('channel_axis') != -1:
            return False
    elif image.ndim != 2 or keywords.get('channel_axis') is not None:
        return False
    if min(image.shape[:2]) < 2:
        return False
    diameter = keywords.get('diameter')
    if diameter is not None:
        if isinstance(diameter, (bool, np.bool_)) or not np.isscalar(diameter):
            return False
        try:
            if not np.isfinite(float(diameter)) or float(diameter) <= 0:
                return False
        except (TypeError, ValueError):
            return False
    api = _single_trace_api()
    return (api is not None and type(model) is api[0]
            and getattr(model.eval, '__func__', None) is api[1])


#: How often a deferred trace that ran out of GPU memory is tried again,
#: after the cached blocks are freed, before the error reaches the caller.
_TRACE_OOM_RETRIES = 3


class _DeferredTracer:
    """Trace the masks of single-image network calls on one helper thread (item 1069).

    The caller keeps the network on its own thread under the governor, so
    the next network call starts while the masks of the last one are traced
    from host flows on an independent CUDA stream. Tracing calls run one at a
    time in submission order; :meth:`eval` returns a future of the mask that
    the public combined ``eval`` returns. A call outside the checked contract
    (:func:`_can_defer`) runs combined on the caller's thread and its future
    is already done. :meth:`close` drains the helper before the caller frees
    the model.

    :param trace: ``trace(flow, shape, keywords, device, stream, api)``;
        :func:`_trace_mask` by default (tests pass a stand-in).
    """

    def __init__(self, trace=None):
        """Start the helper thread lazily."""
        self._trace = trace or _trace_mask
        self._executor = None
        self._streams = {}
        self._lock = threading.Lock()

    def _stream(self, device):
        """One tracing stream per device."""
        key = str(device)
        with self._lock:
            if key not in self._streams:
                import torch

                self._streams[key] = torch.cuda.Stream(device=device)
            return self._streams[key]

    def eval(self, model, image, network, flows_out=None, **keywords):
        """Run the network now and trace its mask later.

        :param model: the Cellpose model ``network`` evaluates.
        :param image: the one image.
        :param network: ``network(**options)`` returns the public eval tuple
            of ``image``; it is called with ``compute_masks=False`` for a
            deferred call and with no options for a combined one (the caller
            wraps the governor and tile batch around it).
        :param flows_out: a dict, or None. Given, it receives ``flows``, the
            public eval flows of ``image`` (item 1107d: the cellprob map is
            ``flows[2]``), on both the deferred and the combined path.
        :param keywords: the public eval options ``network`` passes, used
            to check the contract and to trace.
        :returns: a future of the mask.
        """
        from concurrent.futures import Future

        if not _can_defer(model, image, keywords):
            done = Future()
            result = network()
            if flows_out is not None:
                flows_out['flows'] = result[1]
            done.set_result(result[0])
            return done
        _empty, flow, _style = network(compute_masks=False)
        if flows_out is not None:
            flows_out['flows'] = flow
        with self._lock:
            if self._executor is None:
                self._executor = ThreadPoolExecutor(1, thread_name_prefix='spacr-trace')
        device = getattr(model, 'device', None)
        stream, api = self._stream(device), _single_trace_api()
        shape = tuple(image.shape[:2])
        return self._executor.submit(self._traced, flow, shape, dict(keywords),
                                     device, stream, api)

    def _traced(self, flow, shape, keywords, device, stream, api):
        """One trace, tried again after an out-of-memory error with the cache freed."""
        from ._gpu_governor import _is_oom, _release

        for attempt in range(_TRACE_OOM_RETRIES + 1):
            try:
                return self._trace(flow, shape, keywords, device, stream, api)
            except BaseException as error:
                if not _is_oom(error) or attempt == _TRACE_OOM_RETRIES:
                    raise
                _release()
                import time

                time.sleep(1.0)

    def close(self, cancel=False):
        """Wait for every submitted trace (or drop the ones not started)."""
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=bool(cancel))
            self._executor = None
